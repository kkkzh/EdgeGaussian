#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#
import os
import torch
from random import randint
import random
import sys
import uuid
import time
import json
from omegaconf import OmegaConf
from omegaconf.dictconfig import DictConfig

import numpy as np
import cv2
from tqdm import tqdm
import shutil

sys.path.append("./thirdparty/gaussian_splatting")

from thirdparty.gaussian_splatting.utils.general_utils import safe_state
from argparse import ArgumentParser, Namespace
from thirdparty.gaussian_splatting.arguments import ModelParams, PipelineParams, OptimizationParams, get_combined_args


def getparser():
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)  # we put more parameters in optimization params, just for convenience.
    pp = PipelineParams(parser)
    parser.add_argument("--ip", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=6029)
    parser.add_argument("--debug_from", type=int, default=-2)
    parser.add_argument("--detect_anomaly", action="store_true", default=False)
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[7_000, 10000, 12000, 25_000, 30_000])
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[])

    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--start_checkpoint", type=str, default=None)
    parser.add_argument("--densify", type=int, default=1, help="densify =1, we control points on N3d dataset")
    parser.add_argument("--duration", type=int, default=5, help="5 debug , 50 used")
    parser.add_argument("--basicfunction", type=str, default="gaussian")
    parser.add_argument("--rgbfunction", type=str, default="rgbv1")
    parser.add_argument("--rdpip", type=str, default="v2")
    parser.add_argument("--configpath", type=str, default="None")

    # 4dsh
    parser.add_argument("--gaussian_dim", type=int, default=3)
    parser.add_argument("--time_duration", nargs=2, type=float, default=[0.0, 10.0])
    parser.add_argument('--num_pts', type=int, default=100_000)
    parser.add_argument('--num_pts_ratio', type=float, default=1.0)
    parser.add_argument("--rot_4d", action="store_true")
    parser.add_argument("--force_sh_3d", action="store_true")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--seed", type=int, default=6666)
    parser.add_argument("--exhaust_test", action="store_true")
    parser.add_argument("--logger", type=str, default="wandb")
    parser.add_argument("--resume", action="store_true")

    # regularization
    parser.add_argument("--transmittance_regularization", type=bool, default=False)

    # mesh deformation
    parser.add_argument("--deformation_method", type=str, default='none', help='The method of poly mesh deformation')

    # ------ sugar params ------
    # Data and vanilla 3DGS checkpoint
    # parser.add_argument('-s', '--scene_path', type=str, help='(Required) path to the scene data to use.')
    # parser.add_argument('-c', '--checkpoint_path', type=str, help='(Required) path to the vanilla 3D Gaussian Splatting Checkpoint to load.')
    parser.add_argument('-o', '--output_dir', type=str, help='(Required) path to save the sugar model.')
    parser.add_argument('--iteration_to_load', type=int, default=7000, help='iteration to load.')
    parser.add_argument('--test_type', type=str, help="choose from ['coarse-sugar', 'coarse-mesh', 'refined-sugar, 'refined-mesh']")

    # Regularization for coarse SuGaR
    parser.add_argument('--regularization_type', type=str,
                        help='(Required) Type of regularization to use for coarse SuGaR. Can be "sdf" or "density". '
                             'For reconstructing detailed objects centered in the scene with 360° coverage, "density" provides a better foreground mesh. '
                             'For a stronger regularization and a better balance between foreground and background, choose "sdf".')

    # Extract mesh
    parser.add_argument('-l', '--surface_level', type=float, default=0.3,
                        help='Surface level to extract the mesh at. Default is 0.3')
    parser.add_argument('-v', '--n_vertices_in_mesh', type=int, default=1_000_000,
                        help='Number of vertices in the extracted mesh.')
    parser.add_argument('-b', '--bboxmin', type=str, default=None,
                        help='Min coordinates to use for foreground.')
    parser.add_argument('-B', '--bboxmax', type=str, default=None,
                        help='Max coordinates to use for foreground.')
    parser.add_argument('--center_bbox', type=bool, default=True,
                        help='If True, center the bbox. Default is False.')

    # Parameters for refined SuGaR
    parser.add_argument('-g', '--gaussians_per_triangle', type=int, default=1,
                        help='Number of gaussians per triangle.')
    parser.add_argument('-f', '--refinement_iterations', type=int, default=15_000,
                        help='Number of refinement iterations.')
    parser.add_argument('--rasterizer', type=str, default='nvdiffrast',
                        help='select from nvdiffrast or pytorch3d.')

    # (Optional) Parameters for textured mesh extraction
    parser.add_argument('-t', '--export_uv_textured_mesh', type=bool, default=True,
                        help='If True, will export a textured mesh as an .obj file from the refined SuGaR model. '
                             'Computing a traditional colored UV texture should take less than 10 minutes.')
    parser.add_argument('--square_size',
                        default=10, type=int, help='Size of the square to use for the UV texture.')
    parser.add_argument('--postprocess_mesh', type=bool, default=False,
                        help='If True, postprocess the mesh by removing border triangles with low-density. '
                             'This step takes a few minutes and is not needed in general, as it can also be risky. '
                             'However, it increases the quality of the mesh in some cases, especially when an object is visible only from one side.')
    parser.add_argument('--postprocess_density_threshold', type=float, default=0.1,
                        help='Threshold to use for postprocessing the mesh.')
    parser.add_argument('--postprocess_iterations', type=int, default=5,
                        help='Number of iterations to use for postprocessing the mesh.')

    # performance evaluation
    parser.add_argument('--exp_name', type=str, help='The directory which contains ckpt of the coarse sugar')
    parser.add_argument('--ply_name', type=str, help='The name of coarse mesh')
    parser.add_argument('--refined_name', type=str, default=None, help='The directory which contains ckpt of the refined sugar')
    parser.add_argument('--refined_mesh_name', type=str, default=None, help='The name of refined ff ply')
    parser.add_argument('--refined_rest_name', type=str, default=None, help='The directory which contains ckpt of the refined rest sugar')
    parser.add_argument('--refined_rest_mesh_name', type=str, default=None, help='The name of refined ff rest obj')
    parser.add_argument('--deformation', type=str, default=None, help='The directory which contains ckpt of the deformation field')

    # (Optional) PLY file export
    parser.add_argument('--export_ply', action='store_true', default=False, help='If True, export a colored ply file with the refined nerf2mesh model in stage1.')
    parser.add_argument('--export_obj', action='store_true', default=False,
                        help='If True, export a textured obj files with the refined nerf2mesh model in stage1.')

    # (Optional) Default configurations
    parser.add_argument('--low_poly', type=bool, default=False,
                        help='Use standard config for a low poly mesh, with 200k vertices and 6 Gaussians per triangle.')
    parser.add_argument('--high_poly', type=bool, default=False,
                        help='Use standard config for a high poly mesh, with 1M vertices and 1 Gaussians per triangle.')
    parser.add_argument('--refinement_time', type=str, default=None,
                        help="Default configs for time to spend on refinement. Can be 'short', 'medium' or 'long'.")

    # Evaluation split
    # parser.add_argument('--eval', type=bool, default=True, help='Use eval split.')

    # ------ sugar params end ------

    args = parser.parse_args(sys.argv[1:])

    # print("Optimizing " + args.model_path)

    # Initialize system state (RNG)
    safe_state(args.quiet)

    # It would better use CUDA_VISIBLE_DEVICES={gpu} in cmd
    torch.autograd.set_detect_anomaly(args.detect_anomaly)

    # incase we provide config file not directly pass to the file
    if os.path.exists(args.configpath) and args.configpath != "None":
        extension = os.path.splitext(args.configpath)
        if extension == '.json':
            print("overload json config from " + args.configpath)
            config = json.load(open(args.configpath))
            for k in config.keys():
                try:
                    value = getattr(args, k)
                    newvalue = config[k]
                    setattr(args, k, newvalue)
                except:
                    print("failed set config: " + k)
            print("finish load config from " + args.configpath)
        elif extension == '.yaml' or '.yml':
            print("overload yaml config from " + args.configpath)
            cfg = OmegaConf.load(args.configpath)
            def recursive_merge(key, host):
                if isinstance(host[key], DictConfig):
                    for key1 in host[key].keys():
                        recursive_merge(key1, host[key])
                else:
                    assert hasattr(args, key), key
                    setattr(args, key, host[key])

            for k in cfg.keys():
                recursive_merge(k, cfg)
            print("finish load config from " + args.configpath)
    else:
        raise ValueError("config file not exist or not provided")

    if not os.path.exists(args.model_path):
        os.makedirs(args.model_path)

    return args, lp.extract(args), op.extract(args), pp.extract(args)


def getrenderparts(render_pkg):
    return render_pkg["render"], render_pkg["viewspace_points"], render_pkg["visibility_filter"], render_pkg["radii"]


def gettestparse():
    parser = ArgumentParser(description="Testing script parameters")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)

    parser.add_argument("--test_iteration", default=-1, type=int)
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--skip_test", action="store_true")
    parser.add_argument("--multiview", action="store_true")
    parser.add_argument("--duration", default=50, type=int)
    parser.add_argument("--rgbfunction", type=str, default="rgbv1")
    parser.add_argument("--rdpip", type=str, default="v3")
    parser.add_argument("--valloader", type=str, default="colmap")
    parser.add_argument("--configpath", type=str, default="1")

    parser.add_argument("--quiet", action="store_true")
    args = get_combined_args(parser)
    print("Rendering " + args.model_path)
    # configpath
    safe_state(args.quiet)

    multiview = True if args.valloader.endswith("mv") else False

    if os.path.exists(args.configpath) and args.configpath != "None":
        print("overload config from " + args.configpath)
        config = json.load(open(args.configpath))
        for k in config.keys():
            try:
                value = getattr(args, k)
                newvalue = config[k]
                setattr(args, k, newvalue)
            except:
                print("failed set config: " + k)
        print("finish load config from " + args.configpath)
        print("args: " + str(args))

        return args, model.extract(args), pipeline.extract(args), multiview


def getcolmapsinglen3d(folder, offset):

    folder = os.path.join(folder, "colmap_" + str(offset))
    assert os.path.exists(folder)

    dbfile = os.path.join(folder, "input.db")
    inputimagefolder = os.path.join(folder, "input")
    distortedmodel = os.path.join(folder, "distorted/sparse")
    step2model = os.path.join(folder, "tmp")
    if not os.path.exists(step2model):
        os.makedirs(step2model)

    manualinputfolder = os.path.join(folder, "manual")
    if not os.path.exists(distortedmodel):
        os.makedirs(distortedmodel)

    featureextract = "colmap feature_extractor --database_path " + dbfile + " --image_path " + inputimagefolder

    exit_code = os.system(featureextract)
    if exit_code != 0:
        exit(exit_code)

    featurematcher = "colmap exhaustive_matcher --database_path " + dbfile
    exit_code = os.system(featurematcher)
    if exit_code != 0:
        exit(exit_code)

    # threshold is from   https://github.com/google-research/multinerf/blob/5b4d4f64608ec8077222c52fdf814d40acc10bc1/scripts/local_colmap_and_resize.sh#L62
    triandmap = (
        "colmap point_triangulator --database_path "
        + dbfile
        + " --image_path "
        + inputimagefolder
        + " --output_path "
        + distortedmodel
        + " --input_path "
        + manualinputfolder
        + " --Mapper.ba_global_function_tolerance=0.000001"
    )

    exit_code = os.system(triandmap)
    if exit_code != 0:
        exit(exit_code)
    print(triandmap)

    img_undist_cmd = (
        "colmap"
        + " image_undistorter --image_path "
        + inputimagefolder
        + " --input_path "
        + distortedmodel
        + " --output_path "
        + folder
        + " --output_type COLMAP"
    )
    exit_code = os.system(img_undist_cmd)
    if exit_code != 0:
        exit(exit_code)
    print(img_undist_cmd)

    removeinput = "rm -r " + inputimagefolder
    exit_code = os.system(removeinput)
    if exit_code != 0:
        exit(exit_code)

    files = os.listdir(folder + "/sparse")
    os.makedirs(folder + "/sparse/0", exist_ok=True)
    for file in files:
        if file == "0":
            continue
        source_file = os.path.join(folder, "sparse", file)
        destination_file = os.path.join(folder, "sparse", "0", file)
        shutil.move(source_file, destination_file)


def getcolmapsingleimundistort(folder, offset):

    folder = os.path.join(folder, "colmap_" + str(offset))
    assert os.path.exists(folder)

    dbfile = os.path.join(folder, "input.db")
    inputimagefolder = os.path.join(folder, "input")
    distortedmodel = os.path.join(folder, "distorted/sparse")
    step2model = os.path.join(folder, "tmp")
    if not os.path.exists(step2model):
        os.makedirs(step2model)

    manualinputfolder = os.path.join(folder, "manual")
    if not os.path.exists(distortedmodel):
        os.makedirs(distortedmodel)

    featureextract = (
        "colmap feature_extractor SiftExtraction.max_image_size 6000 --database_path "
        + dbfile
        + " --image_path "
        + inputimagefolder
    )

    exit_code = os.system(featureextract)
    if exit_code != 0:
        exit(exit_code)

    featurematcher = "colmap exhaustive_matcher --database_path " + dbfile
    exit_code = os.system(featurematcher)
    if exit_code != 0:
        exit(exit_code)

    triandmap = (
        "colmap point_triangulator --database_path "
        + dbfile
        + " --image_path "
        + inputimagefolder
        + " --output_path "
        + distortedmodel
        + " --input_path "
        + manualinputfolder
        + " --Mapper.ba_global_function_tolerance=0.000001"
    )

    exit_code = os.system(triandmap)
    if exit_code != 0:
        exit(exit_code)
    print(triandmap)

    img_undist_cmd = (
        "colmap"
        + " image_undistorter --image_path "
        + inputimagefolder
        + " --input_path "
        + distortedmodel
        + " --output_path "
        + folder
        + " --output_type COLMAP "
    )  # --blank_pixels 1
    exit_code = os.system(img_undist_cmd)
    if exit_code != 0:
        exit(exit_code)
    print(img_undist_cmd)

    removeinput = "rm -r " + inputimagefolder
    exit_code = os.system(removeinput)
    if exit_code != 0:
        exit(exit_code)

    files = os.listdir(folder + "/sparse")
    os.makedirs(folder + "/sparse/0", exist_ok=True)
    # Copy each file from the source directory to the destination directory
    for file in files:
        if file == "0":
            continue
        source_file = os.path.join(folder, "sparse", file)
        destination_file = os.path.join(folder, "sparse", "0", file)
        shutil.move(source_file, destination_file)


def getcolmapsingleimdistort(folder, offset):

    folder = os.path.join(folder, "colmap_" + str(offset))
    assert os.path.exists(folder)

    dbfile = os.path.join(folder, "input.db")
    inputimagefolder = os.path.join(folder, "input")
    distortedmodel = os.path.join(folder, "distorted/sparse")
    step2model = os.path.join(folder, "tmp")
    if not os.path.exists(step2model):
        os.makedirs(step2model)

    manualinputfolder = os.path.join(folder, "manual")
    if not os.path.exists(distortedmodel):
        os.makedirs(distortedmodel)

    featureextract = (
        "colmap feature_extractor SiftExtraction.max_image_size 6000 --database_path "
        + dbfile
        + " --image_path "
        + inputimagefolder
    )

    exit_code = os.system(featureextract)
    if exit_code != 0:
        exit(exit_code)

    featurematcher = "colmap exhaustive_matcher --database_path " + dbfile
    exit_code = os.system(featurematcher)
    if exit_code != 0:
        exit(exit_code)

    triandmap = (
        "colmap point_triangulator --database_path "
        + dbfile
        + " --image_path "
        + inputimagefolder
        + " --output_path "
        + distortedmodel
        + " --input_path "
        + manualinputfolder
        + " --Mapper.ba_global_function_tolerance=0.000001"
    )

    exit_code = os.system(triandmap)
    if exit_code != 0:
        exit(exit_code)
    print(triandmap)

    img_undist_cmd = (
        "colmap"
        + " image_undistorter --image_path "
        + inputimagefolder
        + " --input_path "
        + distortedmodel
        + " --output_path "
        + folder
        + " --output_type COLMAP "
    )  # --blank_pixels 1
    exit_code = os.system(img_undist_cmd)
    if exit_code != 0:
        exit(exit_code)
    print(img_undist_cmd)

    removeinput = "rm -r " + inputimagefolder
    exit_code = os.system(removeinput)
    if exit_code != 0:
        exit(exit_code)

    files = os.listdir(folder + "/sparse")
    os.makedirs(folder + "/sparse/0", exist_ok=True)
    for file in files:
        if file == "0":
            continue
        source_file = os.path.join(folder, "sparse", file)
        destination_file = os.path.join(folder, "sparse", "0", file)
        shutil.move(source_file, destination_file)


def getcolmapsingletechni(folder, offset):

    folder = os.path.join(folder, "colmap_" + str(offset))
    assert os.path.exists(folder)

    dbfile = os.path.join(folder, "input.db")
    inputimagefolder = os.path.join(folder, "input")
    distortedmodel = os.path.join(folder, "distorted/sparse")
    step2model = os.path.join(folder, "tmp")
    if not os.path.exists(step2model):
        os.makedirs(step2model)

    manualinputfolder = os.path.join(folder, "manual")
    if not os.path.exists(distortedmodel):
        os.makedirs(distortedmodel)

    featureextract = "colmap feature_extractor --database_path " + dbfile + " --image_path " + inputimagefolder

    exit_code = os.system(featureextract)
    if exit_code != 0:
        exit(exit_code)

    featurematcher = "colmap exhaustive_matcher --database_path " + dbfile
    exit_code = os.system(featurematcher)
    if exit_code != 0:
        exit(exit_code)

    triandmap = (
        "colmap point_triangulator --database_path "
        + dbfile
        + " --image_path "
        + inputimagefolder
        + " --output_path "
        + distortedmodel
        + " --input_path "
        + manualinputfolder
        + " --Mapper.ba_global_function_tolerance=0.000001"
    )

    exit_code = os.system(triandmap)
    if exit_code != 0:
        exit(exit_code)
    print(triandmap)

    img_undist_cmd = (
        "colmap"
        + " image_undistorter --image_path "
        + inputimagefolder
        + " --input_path "
        + distortedmodel
        + " --output_path "
        + folder
        + " --output_type COLMAP "
    )  #
    exit_code = os.system(img_undist_cmd)
    if exit_code != 0:
        exit(exit_code)
    print(img_undist_cmd)

    files = os.listdir(folder + "/sparse")
    os.makedirs(folder + "/sparse/0", exist_ok=True)
    for file in files:
        if file == "0":
            continue
        source_file = os.path.join(folder, "sparse", file)
        destination_file = os.path.join(folder, "sparse", "0", file)
        shutil.move(source_file, destination_file)

    return