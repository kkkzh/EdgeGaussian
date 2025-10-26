import io
import os
import sys
import json
import math
import logging
import json
from rich.console import Console
from rich.progress import Progress, track

import torch
import torch.nn.functional as F
import torchvision
import cv2
from pytorch3d.io import load_ply, load_objs_as_meshes
from pytorch3d.renderer import TexturesUV, TexturesVertex, Textures
import nvdiffrast.torch as dr
from pytorch3d.structures import Meshes
import open3d as o3d
import numpy as np
from torch.utils.data import DataLoader
from torchvision.utils import make_grid, save_image
from plyfile import PlyData, PlyElement

from tqdm import tqdm

from edgegaussian_scene.gs_model import FourDSHGaussianSplattingWrapper
from edgegaussian_utils.spherical_harmonics import SH2RGB

sys.path.append("./thirdparty/gaussian_splatting")
from thirdparty.gaussian_splatting.helper3dg import getparser, getrenderparts
from thirdparty.gaussian_splatting.lpipsPyTorch import lpips
from thirdparty.gaussian_splatting.utils.image_utils import psnr, easy_cmap
from thirdparty.gaussian_splatting.utils.loss_utils import ssim

def do_system(arg):
    print(f"==== running: {arg}")
    err = os.system(arg)
    if err:
        print("FATAL: command failed")
        sys.exit(err)


def load_image_as_texture(path):
    image = cv2.imread(path)
    assert image is not None
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = torch.from_numpy(image).float().to('cuda')
    image = image / 255.
    return torch.flip(image, [0])


def hybrid_mesh_gs_eval(args, dymodelparams, dyoptimizationparams, dypipelineparams):
    from edgegaussian_scene.poly_mlp_decouple_model import SuGaR
    CONSOLE = Console(width=120)
    render_mesh_by_nvdiffrast = True

    stage1_path = os.path.join(args.output_dir, 'sd_gs', args.model_path.split("/")[-1], args.exp_name)
    surface_mesh_to_bind_full_path = os.path.join(stage1_path, args.ply_name)  # 'level03_decim300000_depth10.ply'
    assert os.path.exists(surface_mesh_to_bind_full_path), "ply file not found!"
    CONSOLE.print(f'Loading mesh to bind to: {surface_mesh_to_bind_full_path}...')
    o3d_mesh = o3d.io.read_triangle_mesh(surface_mesh_to_bind_full_path)

    frame_idx = [math.ceil(args.time_duration[0] * 30), math.ceil(args.time_duration[1] * 30)]
    dir_name = f"frame_{frame_idx[0]}_to_{frame_idx[1]}"

    stage2_checkpoint_path = os.path.join(args.output_dir, 'sd_gs_mesh', args.model_path.split("/")[-1], dir_name, args.refined_name)
    if not os.path.exists(os.path.join(stage2_checkpoint_path, 'best.pt')):
        stage2_checkpoint_path = os.path.join(args.output_dir, 'sd_gs_mesh', args.model_path.split("/")[-1], args.refined_name)

    # load obj
    obj_path = os.path.join(stage2_checkpoint_path, 'mesh.obj')
    p3d_mesh = load_objs_as_meshes([obj_path], device='cuda')

    v = p3d_mesh.verts_list()[0].cuda()
    f = p3d_mesh.faces_list()[0].int().cuda()
    tex_cls = p3d_mesh.textures
    vt = tex_cls.verts_uvs_list()[0].cuda()
    ft = tex_cls.faces_uvs_list()[0].int().cuda()

    # output
    eval_results_path = os.path.join(stage2_checkpoint_path, 'results-5-1')
    os.makedirs(os.path.join(eval_results_path, 'jpg'), exist_ok=True)
    os.makedirs(os.path.join(eval_results_path, 'static_gl'), exist_ok=True)

    # ====================Load NeRF model and training data====================
    # Load dataset
    CONSOLE.print(f"Loading config {args.model_path}...")
    time_duration = [0.0, 10.0]
    dymodelparams.vr = False
    nerfmodel = FourDSHGaussianSplattingWrapper(
        source_path=args.source_path,
        output_path=args.model_path,
        pipeline=args.rdpip,
        model_params=dymodelparams,
        pipeline_params=dypipelineparams,
        opt_params=dyoptimizationparams,
        time_ordered=True,  # loading all images in timestamp-by-timestamp
        duration=time_duration,
        rot_4d=args.rot_4d,
        force_sh_3d=args.force_sh_3d,
        num_pts=args.num_pts,
        num_pts_ratio=args.num_pts_ratio,
    )
    testing_dataset = nerfmodel.test_cam_dataset

    # ====================Initialize SuGaR model====================
    aabb, saabb = None, None

    ckpt_path = os.path.join(stage2_checkpoint_path, 'best.pt')
    assert os.path.exists(ckpt_path), f"the ckpt of stage2 model not found in {ckpt_path}"
    checkpoint = torch.load(ckpt_path, map_location='cuda')
    if 'aabb' in checkpoint.keys():
        aabb = checkpoint['aabb']
    if 'saabb' in checkpoint.keys():
        saabb = checkpoint['saabb']
    state_dict = checkpoint['state_dict']
    dy_points = state_dict['_dy_points'].float().cuda()
    dy_colors = SH2RGB(state_dict['_dy_features_dc'].squeeze(dim=1)).float()

    args.rgbfunction = args.rgbfunction + '+hsg+deformation3'  # kplane, nerf2mesh
    sugar = SuGaR(
        nerfmodel=nerfmodel,
        rgbfunction=args.rgbfunction,
        pipeline=args.rdpip,
        points=torch.zeros(1),
        colors=torch.zeros(1),
        times=None,
        time_duration=args.time_duration,
        deformation_method=args.deformation_method,
        dy_colors=dy_colors,
        dy_points=dy_points,
        initialize=False,
        render_mesh=False,
        render_both=True,
        render_mesh_by_nvdiffrast=render_mesh_by_nvdiffrast,
        sh_levels=3,
        triangle_scale=1,
        keep_track_of_knn=False,
        knn_to_track=0,
        beta_mode=None,
        freeze_gaussians=False,
        surface_mesh_to_bind=o3d_mesh,
        surface_mesh_thickness=None,
        learn_surface_mesh_positions=True,
        learn_surface_mesh_opacity=False,
        learn_surface_mesh_scales=True,
        n_gaussians_per_surface_triangle=1,
    )

    load_result = sugar.load_state_dict(state_dict, strict=True)

    if aabb is None:
        xyz_max = nerfmodel.pcd.points.max(axis=0)
        xyz_min = nerfmodel.pcd.points.min(axis=0)
    else:
        xyz_max = aabb[0]
        xyz_min = aabb[1]
    sugar.dy_gs_predictor.deformation.deformation_net.set_aabb(xyz_max, xyz_min)
    sxyz_max, sxyz_min = None, None
    if hasattr(sugar.color_field, 'hex_encoder'):
        if saabb is None:
            sxyz_max = sugar._points.max(axis=0).values
            sxyz_max = sxyz_max.detach().cpu().numpy()
            sxyz_min = sugar._points.min(axis=0).values
            sxyz_min = sxyz_min.detach().cpu().numpy()
        else:
            sxyz_max = saabb[0]
            sxyz_min = saabb[1]
        sugar.color_field.hex_encoder.encoder.set_aabb(sxyz_max, sxyz_min)

    CONSOLE.print(f'SuGaR model has been initialized.')

    sugar.eval()

    all_textures = []
    for quantize_timestamp in np.arange(0, 10, 1):
        albedo_path = os.path.join(stage2_checkpoint_path, f'color_{quantize_timestamp}.jpg')
        # specular1_path = os.path.join(stage2_checkpoint_path, f'specular1_{timestamp}.jpg')
        # specular2_path = os.path.join(stage2_checkpoint_path, f'specular2_{timestamp}.jpg')
        # specular3_path = os.path.join(stage2_checkpoint_path, f'specular3_{timestamp}.jpg')
        # specular4_path = os.path.join(stage2_checkpoint_path, f'specular4_{timestamp}.jpg')
        # texture_paths = [albedo_path, specular1_path, specular2_path, specular3_path, specular4_path]
        tex = load_image_as_texture(albedo_path)
        all_textures.append(tex)

    with torch.no_grad():
        psnr_t, ssim_t, lpips_t = [], [], []
        pbar = tqdm(total=300, desc='Evaluating')
        for i in range(300):
            timestamp = nerfmodel.timestamps[i]
            testing_dataset.set_timestamp(timestamp=timestamp)
            gt_image, gs_camera, p3d_camera = testing_dataset[0]
            gt_image = gt_image.cuda()
            gs_camera = gs_camera.cuda()

            # load texture
            quantize_timestamp = math.floor(timestamp)
            texture_maps = [all_textures[quantize_timestamp]]
            # render static image
            static_img = sugar.render_static_image_from_obj(gs_camera, v, f, vt, ft, texture_maps, shading='albedo')

            # loading dynamic image
            dynamic_img = cv2.imread(os.path.join(eval_results_path, f'dynamic/dec_dynamic_{i:04d}.png'), cv2.IMREAD_UNCHANGED)
            dynamic_img = cv2.cvtColor(dynamic_img, cv2.COLOR_BGR2RGB)  # H W C
            dynamic_img = dynamic_img.transpose(2, 0, 1)  # C H W
            dynamic_img = torch.tensor(dynamic_img, dtype=torch.float, device='cuda:0')
            dynamic_img /= 255.0

            alpha_img = cv2.imread(os.path.join(eval_results_path, f'alpha/dec_alpha_{i:04d}.png'), cv2.IMREAD_UNCHANGED)
            alpha_img = cv2.cvtColor(alpha_img, cv2.COLOR_BGR2RGB)  # H W C
            alpha_img = alpha_img.transpose(2, 0, 1)  # C H W
            alpha_img = torch.tensor(alpha_img, dtype=torch.float, device='cuda:0')
            alpha_img /= 255.0

            hy_pred_rgb = dynamic_img + (1 - alpha_img) * static_img
            # hy_pred_rgb = dynamic_img + alpha_img * static_img
            hy_pred_rgb = hy_pred_rgb.clamp(0, 1)

            gt_image = gt_image.unsqueeze(0).contiguous()
            hy_pred_rgb = hy_pred_rgb.unsqueeze(0).contiguous()
            p_ssim = ssim(hy_pred_rgb, gt_image)
            p_psnr = psnr(hy_pred_rgb, gt_image)
            p_lpips = lpips(hy_pred_rgb, gt_image, net_type='vgg')
            # print(f"PSNR={p_psnr.item()}, SSIM={p_ssim.item()}, LPIPS={p_lpips.item()}")

            hy_pred_rgb = hy_pred_rgb.squeeze(0)
            hy_pred_rgb = hy_pred_rgb.permute(1, 2, 0)
            hy_pred_rgb = hy_pred_rgb.detach().cpu().numpy()
            hy_pred_rgb = (hy_pred_rgb * 255).astype(np.uint8)
            hy_pred_rgb = cv2.cvtColor(hy_pred_rgb[..., :3], cv2.COLOR_RGB2BGR)  # albedo
            cv2.imwrite(os.path.join(eval_results_path, 'jpg', f'mgs_{i:04d}.png'), hy_pred_rgb, [cv2.IMWRITE_PNG_COMPRESSION, 3])

            static_img = static_img.permute(1, 2, 0)
            static_img = static_img.detach().cpu().numpy()
            static_img = (static_img * 255).astype(np.uint8)
            static_img = cv2.cvtColor(static_img[..., :3], cv2.COLOR_RGB2BGR)  # albedo
            cv2.imwrite(os.path.join(eval_results_path, f'static_gl/static_{i:04d}.png'), static_img, [cv2.IMWRITE_PNG_COMPRESSION, 3])

            psnr_t.append(p_psnr.item())
            ssim_t.append(p_ssim.item())
            lpips_t.append(p_lpips.item())

            pbar.set_description(f"PSNR={p_psnr.item():4f}, SSIM={p_ssim.item():4f}, LPIPS={p_lpips.item():4f}")
            pbar.update(1)

        psnr_m = sum(psnr_t) / len(psnr_t)
        ssim_m = sum(ssim_t) / len(ssim_t)
        lpips_m = sum(lpips_t) / len(lpips_t)

        print(f"PSNR={psnr_m}, SSIM={ssim_m}, LPIPS={lpips_m}")
        # do_system(f"/usr/bin/ffmpeg -y -framerate 30 -i {eval_results_path}/mgs/mgs_%04d.png "
        #           f"-c:v hevc_nvenc -pix_fmt yuv420p -b:v 6M -preset llhq "
        #           f"{eval_results_path}/mgs.mp4")


def hybrid_neumesh_gs_eval(args, dymodelparams, dyoptimizationparams, dypipelineparams):
    from edgegaussian_scene.poly_mlp_decouple_model import SuGaR
    CONSOLE = Console(width=120)
    render_mesh_by_nvdiffrast = True

    stage1_path = os.path.join(args.output_dir, 'sd_gs', args.model_path.split("/")[-1], args.exp_name)
    surface_mesh_to_bind_full_path = os.path.join(stage1_path, args.ply_name)
    assert os.path.exists(surface_mesh_to_bind_full_path), f"ply file not found in {surface_mesh_to_bind_full_path}"
    CONSOLE.print(f'Loading mesh to bind to: {surface_mesh_to_bind_full_path}...')
    o3d_mesh = o3d.io.read_triangle_mesh(surface_mesh_to_bind_full_path)

    frame_idx = [math.ceil(args.time_duration[0] * 30), math.ceil(args.time_duration[1] * 30)]
    dir_name = f"frame_{frame_idx[0]}_to_{frame_idx[1]}"

    stage2_checkpoint_path = os.path.join(args.output_dir, 'sd_gs_mesh', args.model_path.split("/")[-1], dir_name, args.refined_name)
    if not os.path.exists(os.path.join(stage2_checkpoint_path, 'best.pt')):
        stage2_checkpoint_path = os.path.join(args.output_dir, 'sd_gs_mesh', args.model_path.split("/")[-1], args.refined_name)

    # output
    eval_results_path = os.path.join(stage2_checkpoint_path, 'results-5-1')
    os.makedirs(os.path.join(eval_results_path, 'dynamic'), exist_ok=True)
    os.makedirs(os.path.join(eval_results_path, 'alpha'), exist_ok=True)  # transmittance
    os.makedirs(os.path.join(eval_results_path, 'transmittance'), exist_ok=True)
    os.makedirs(os.path.join(eval_results_path, 'static'), exist_ok=True)
    os.makedirs(os.path.join(eval_results_path, 'fused'), exist_ok=True)

    # ====================Load NeRF model and training data====================
    # Load dataset
    CONSOLE.print(f"Loading config {args.model_path}...")
    time_duration = [0.0, 10.0]
    dymodelparams.vr = False
    nerfmodel = FourDSHGaussianSplattingWrapper(
        source_path=args.source_path,
        output_path=args.model_path,
        pipeline=args.rdpip,
        model_params=dymodelparams,
        pipeline_params=dypipelineparams,
        opt_params=dyoptimizationparams,
        time_ordered=True,  # loading all images in timestamp-by-timestamp
        duration=time_duration,
        rot_4d=args.rot_4d,
        force_sh_3d=args.force_sh_3d,
        num_pts=args.num_pts,
        num_pts_ratio=args.num_pts_ratio,
    )
    testing_dataset = nerfmodel.test_cam_dataset

    # ====================Initialize SuGaR model====================
    aabb, saabb = None, None

    ckpt_path = os.path.join(stage2_checkpoint_path, 'best.pt')
    assert os.path.exists(ckpt_path), f"the ckpt of stage2 model not found in {ckpt_path}"
    checkpoint = torch.load(ckpt_path, map_location='cuda')

    if 'aabb' in checkpoint.keys():
        aabb = checkpoint['aabb']
    if 'saabb' in checkpoint.keys():
        saabb = checkpoint['saabb']
    state_dict = checkpoint['state_dict']
    dy_points = state_dict['_dy_points'].float().cuda()
    dy_colors = SH2RGB(state_dict['_dy_features_dc'].squeeze(dim=1)).float()

    args.rgbfunction = args.rgbfunction + '+hsg+deformation3'  # kplane, nerf2mesh
    args.rdpip = 'train_ours_3dsh'
    sugar = SuGaR(
        nerfmodel=nerfmodel,
        rgbfunction=args.rgbfunction,
        pipeline=args.rdpip,
        points=torch.zeros(1),
        colors=torch.zeros(1),
        times=None,
        time_duration=args.time_duration,
        deformation_method=args.deformation_method,
        dy_colors=dy_colors,
        dy_points=dy_points,
        initialize=False,
        render_mesh=False,
        render_both=True,
        render_mesh_by_nvdiffrast=render_mesh_by_nvdiffrast,
        sh_levels=3,
        triangle_scale=1,
        keep_track_of_knn=False,
        knn_to_track=0,
        beta_mode=None,
        freeze_gaussians=False,
        surface_mesh_to_bind=o3d_mesh,
        surface_mesh_thickness=None,
        learn_surface_mesh_positions=True,
        learn_surface_mesh_opacity=False,
        learn_surface_mesh_scales=True,
        n_gaussians_per_surface_triangle=1,
    )

    load_result = sugar.load_state_dict(state_dict, strict=True)

    if aabb is None:
        xyz_max = nerfmodel.pcd.points.max(axis=0)
        xyz_min = nerfmodel.pcd.points.min(axis=0)
    else:
        xyz_max = aabb[0]
        xyz_min = aabb[1]
    sugar.dy_gs_predictor.deformation.deformation_net.set_aabb(xyz_max, xyz_min)
    sxyz_max, sxyz_min = None, None
    if hasattr(sugar.color_field, 'hex_encoder'):
        if saabb is None:
            sxyz_max = sugar._points.max(axis=0).values
            sxyz_max = sxyz_max.detach().cpu().numpy()
            sxyz_min = sugar._points.min(axis=0).values
            sxyz_min = sxyz_min.detach().cpu().numpy()
        else:
            sxyz_max = saabb[0]
            sxyz_min = saabb[1]
        sugar.color_field.hex_encoder.encoder.set_aabb(sxyz_max, sxyz_min)

    CONSOLE.print(f'SuGaR model has been initialized.')

    sugar.eval()

    static_imgs = []
    dynamic_imgs = []
    dynamic_opas = []
    with torch.no_grad():
        # rendering
        if not os.path.exists(os.path.join(eval_results_path, 'dynamic/dynamic_0001.png')):
            for i in tqdm(range(300), total=300, desc='Rendering'):
                # render dynamic imaage
                timestamp = nerfmodel.timestamps[i]
                testing_dataset.set_timestamp(timestamp=timestamp)
                gt_image, gs_camera, p3d_camera = testing_dataset[0]
                # gt_image = gt_image.cuda()
                gs_camera = gs_camera.cuda()

                dy_gs_outputs = sugar.render_image_3d_gaussian_rasterizer(
                    nerf_camera=gs_camera,
                    p3d_camera=p3d_camera,
                    time_idx=None,
                    iteration=None,
                    verbose=False,
                    bg_color_channel=None,
                    render_canonical=False,
                    pred_position=True,
                    pred_st_color=False,
                    render_static_only=False,
                    render_dynamic_only=True,
                    return_colors=True
                )

                dynamic_img = dy_gs_outputs["image"].clamp(0, 1)
                dynamic_img = dynamic_img.permute(1, 2, 0)
                dynamic_img = dynamic_img.detach().cpu().numpy()
                dynamic_img = (dynamic_img * 255).astype(np.uint8)
                dynamic_img = cv2.cvtColor(dynamic_img, cv2.COLOR_RGB2BGR)
                cv2.imwrite(os.path.join(eval_results_path, f'dynamic/dynamic_{i:04d}.png'), dynamic_img, [cv2.IMWRITE_PNG_COMPRESSION, 0])

                # blending = 1 - dy_gs_outputs["alpha"].clamp(0, 1)
                blending = dy_gs_outputs["alpha"].clamp(0, 1)
                dynamic_img = torch.cat([blending] * 3, dim=0)
                dynamic_img = dynamic_img.permute(1, 2, 0)
                dynamic_img = dynamic_img.detach().cpu().numpy()
                dynamic_img = (dynamic_img * 255).astype(np.uint8)
                dynamic_img = cv2.cvtColor(dynamic_img, cv2.COLOR_RGB2BGR)
                cv2.imwrite(os.path.join(eval_results_path, f'alpha/alpha_{i:04d}.png'), dynamic_img, [cv2.IMWRITE_PNG_COMPRESSION, 0])

                # render static image
                # st_mesh_output = sugar.render_image_nvdiffrast(gs_camera, p3d_camera, pred_position=True, shading='albedo')
                # static_img = st_mesh_output['image']
                # static_img = static_img.permute(1, 2, 0)
                # static_img = static_img.detach().cpu().numpy()
                # static_img = (static_img * 255).astype(np.uint8)
                # static_img = cv2.cvtColor(static_img[..., :3], cv2.COLOR_RGB2BGR)  # albedo
                # cv2.imwrite(os.path.join(eval_results_path, f'static/static_{i:04d}.png'), static_img, [cv2.IMWRITE_PNG_COMPRESSION, 3])

        # codec
        if not os.path.exists(os.path.join(eval_results_path, 'dynamic/dec_dynamic_0001.png')):
            do_system(f"/usr/bin/ffmpeg -y -framerate 30 -i {eval_results_path}/dynamic/dynamic_%04d.png "
                      f"-c:v hevc_nvenc -pix_fmt yuv420p -b:v 10M -preset llhq "
                      f"{eval_results_path}/dynamic.mp4")

            do_system(f"/usr/bin/ffmpeg -y -framerate 30 -i {eval_results_path}/alpha/alpha_%04d.png "
                      f"-c:v hevc_nvenc -pix_fmt yuv420p -b:v 2M -preset llhq "
                      f"{eval_results_path}/alpha.mp4")

            do_system(f"/usr/bin/ffmpeg -i {eval_results_path}/dynamic.mp4 -c:v png -compression_level 0 -start_number 0 -f image2 {eval_results_path}/dynamic/dec_dynamic_%04d.png")
            do_system(f"/usr/bin/ffmpeg -i {eval_results_path}/alpha.mp4 -c:v png -compression_level 0 -start_number 0 -f image2 {eval_results_path}/alpha/dec_alpha_%04d.png")

        psnr_t, ssim_t, lpips_t = [], [], []
        pbar = tqdm(total=300, desc='Evaluating')
        for i in range(300):
            timestamp = nerfmodel.timestamps[i]
            testing_dataset.set_timestamp(timestamp=timestamp)
            gt_image, gs_camera, p3d_camera = testing_dataset[0]
            gt_image = gt_image.cuda()

            dynamic_img = cv2.imread(os.path.join(eval_results_path, f'dynamic/dec_dynamic_{i:04d}.png'), cv2.IMREAD_UNCHANGED)
            dynamic_img = cv2.cvtColor(dynamic_img, cv2.COLOR_BGR2RGB)  # H W C
            dynamic_img = dynamic_img.transpose(2, 0, 1)  # C H W
            dynamic_img = torch.tensor(dynamic_img, dtype=torch.float, device='cuda:0')
            dynamic_img /= 255.0

            alpha_img = cv2.imread(os.path.join(eval_results_path, f'alpha/dec_alpha_{i:04d}.png'), cv2.IMREAD_UNCHANGED)
            alpha_img = cv2.cvtColor(alpha_img, cv2.COLOR_BGR2RGB)  # H W C
            alpha_img = alpha_img.transpose(2, 0, 1)  # C H W
            alpha_img = torch.tensor(alpha_img, dtype=torch.float, device='cuda:0')
            alpha_img /= 255.0

            # static_img = cv2.imread(os.path.join(eval_results_path, f'static_{i:04d}.png'), cv2.IMREAD_UNCHANGED)
            # static_img = cv2.cvtColor(static_img, cv2.COLOR_BGR2RGB)  # H W C
            # static_img = static_img.transpose(2, 0, 1)  # C H W
            # static_img = torch.tensor(static_img, dtype=torch.float, device='cuda:0')
            # static_img /= 255.0
            gs_camera = gs_camera.cuda()
            dy_gs_outputs = sugar.render_image_3d_gaussian_rasterizer(
                nerf_camera=gs_camera,
                p3d_camera=p3d_camera,
                time_idx=None,
                iteration=None,
                verbose=False,
                bg_color_channel=None,
                render_canonical=False,
                pred_position=True,
                pred_st_color=False,
                render_static_only=False,
                render_dynamic_only=True,
                return_colors=True
            )
            st_mesh_output = sugar.render_image_nvdiffrast(gs_camera, p3d_camera, pred_position=True, shading='albedo')
            static_img = st_mesh_output['image']

            hy_pred_rgb = dynamic_img + (1 - alpha_img) * static_img
            # hy_pred_rgb = dynamic_img + alpha_img * static_img
            hy_pred_rgb = hy_pred_rgb.clamp(0, 1)

            gt_image = gt_image.unsqueeze(0).contiguous()
            hy_pred_rgb = hy_pred_rgb.unsqueeze(0).contiguous()
            p_ssim = ssim(hy_pred_rgb, gt_image)
            p_psnr = psnr(hy_pred_rgb, gt_image)
            p_lpips = lpips(hy_pred_rgb, gt_image, net_type='vgg')

            # print(f"PSNR={p_psnr.item()}, SSIM={p_ssim.item()}, LPIPS={p_lpips.item()}")
            hy_pred_rgb = hy_pred_rgb.squeeze(0)
            hy_pred_rgb = hy_pred_rgb.permute(1, 2, 0)
            hy_pred_rgb = hy_pred_rgb.detach().cpu().numpy()
            hy_pred_rgb = (hy_pred_rgb * 255).astype(np.uint8)
            hy_pred_rgb = cv2.cvtColor(hy_pred_rgb[..., :3], cv2.COLOR_RGB2BGR)  # albedo
            cv2.imwrite(os.path.join(eval_results_path, f'fused/nmgs_{i:04d}.png'), hy_pred_rgb, [cv2.IMWRITE_PNG_COMPRESSION, 3])

            psnr_t.append(p_psnr.item())
            ssim_t.append(p_ssim.item())
            lpips_t.append(p_lpips.item())

            pbar.set_description(f"PSNR={p_psnr.item():4f}, SSIM={p_ssim.item():4f}, LPIPS={p_lpips.item():4f}")
            pbar.update(1)

        psnr_m = sum(psnr_t) / len(psnr_t)
        ssim_m = sum(ssim_t) / len(ssim_t)
        lpips_m = sum(lpips_t) / len(lpips_t)

        print(f"PSNR={psnr_m}, SSIM={ssim_m}, LPIPS={lpips_m}")
        do_system(f"/usr/bin/ffmpeg -y -framerate 30 -i {eval_results_path}/fused/nmgs_%04d.png "
                  f"-c:v hevc_nvenc -pix_fmt yuv420p -b:v 6M -preset llhq "
                  f"{eval_results_path}/nmgs.mp4")


def sd_gaussian_eval(args, dymodelparams, dyoptimizationparams, dypipelineparams):
    from edgegaussian_scene.decouple_gaussian_model import SuGaR
    CONSOLE = Console(width=120)

    stage1_path = os.path.join(args.output_dir, 'sd_gs', args.model_path.split("/")[-1], args.exp_name)

    frame_idx = [math.ceil(args.time_duration[0] * 30), math.ceil(args.time_duration[1] * 30)]
    dir_name = f"frame_{frame_idx[0]}_to_{frame_idx[1]}"

    # output
    eval_results_path = os.path.join(stage1_path, 'results')
    os.makedirs(eval_results_path, exist_ok=True)

    # ====================Load NeRF model and training data====================
    # Load dataset
    CONSOLE.print(f"Loading config {args.model_path}...")
    time_duration = [0.0, 10.0]
    nerfmodel = FourDSHGaussianSplattingWrapper(
        source_path=args.source_path,
        output_path=args.model_path,
        pipeline=args.rdpip,
        model_params=dymodelparams,
        pipeline_params=dypipelineparams,
        opt_params=dyoptimizationparams,
        time_ordered=True,  # loading all images in timestamp-by-timestamp
        duration=time_duration,
        rot_4d=args.rot_4d,
        force_sh_3d=args.force_sh_3d,
        num_pts=args.num_pts,
        num_pts_ratio=args.num_pts_ratio,
    )
    testing_dataset = nerfmodel.test_cam_dataset

    # ====================Initialize SuGaR model====================
    aabb, saabb = None, None

    ckpt_path = os.path.join(stage1_path, 'best.pt')
    assert os.path.exists(ckpt_path), f"the ckpt of stage1 model not found in {ckpt_path}"
    checkpoint = torch.load(ckpt_path, map_location='cuda')
    if 'aabb' in checkpoint.keys():
        aabb = checkpoint['aabb']
    if 'saabb' in checkpoint.keys():
        saabb = checkpoint['saabb']
    state_dict = checkpoint['state_dict']
    points = state_dict['_points'].float().cuda()
    features_dc = SH2RGB(state_dict['_features_dc'].squeeze(dim=1)).float()

    dy_points = state_dict['_dy_points'].float().cuda()
    dy_colors = SH2RGB(state_dict['_dy_features_dc'].squeeze(dim=1)).float()

    # args.rgbfunction = args.rgbfunction + '+hsg+deformation3'  # kplane, nerf2mesh
    sugar = SuGaR(
        nerfmodel=nerfmodel,
        rgbfunction=args.rgbfunction,
        pipeline=args.rdpip,
        points=points,
        colors=features_dc,
        time_duration=args.time_duration,
        deformation_method=args.deformation_method,
        dy_colors=dy_colors,
        dy_points=dy_points,
        initialize=False,
        sh_levels=3,
        learnable_positions=True,
        triangle_scale=1,
        keep_track_of_knn=False,
        knn_to_track=0,
        freeze_gaussians=False,
        surface_mesh_to_bind=None,
        surface_mesh_thickness=None,
        learn_surface_mesh_positions=True,
        learn_surface_mesh_opacity=False,
        learn_surface_mesh_scales=True,
        n_gaussians_per_surface_triangle=1,
    )

    load_result = sugar.load_state_dict(state_dict, strict=True)
    sugar.active_sh_level = 3

    if aabb is None:
        xyz_max = nerfmodel.pcd.points.max(axis=0)
        xyz_min = nerfmodel.pcd.points.min(axis=0)
    else:
        xyz_max = aabb[0]
        xyz_min = aabb[1]
    sugar.dy_gs_predictor.deformation.deformation_net.set_aabb(xyz_max, xyz_min)

    sugar.eval()
    with torch.no_grad():
        timestamp = nerfmodel.timestamps[150]
        testing_dataset.set_timestamp(timestamp=timestamp)
        gt_image, gs_camera, p3d_camera = testing_dataset[0]
        gs_camera = gs_camera.cuda()

        outputs = sugar.render_image_3d_gaussian_rasterizer(
            nerf_camera=gs_camera,
            p3d_camera=p3d_camera,
            time_idx=None,
            iteration=0,
            bg_color_channel=None,
            pred_st_color=False,
            render_canonical=False,
            return_opacities=True,
        )
        pred_rgb = outputs['image'].clamp(0, 1)  # C, H, W
        pred_rgb = pred_rgb.permute(1, 2, 0)
        pred_rgb = pred_rgb.detach().cpu().numpy()
        pred_rgb = (pred_rgb * 255).astype(np.uint8)
        pred_rgb = cv2.cvtColor(pred_rgb, cv2.COLOR_RGB2BGR)
        cv2.imwrite(os.path.join(eval_results_path, f'pred_rgb_150.png'), pred_rgb, [cv2.IMWRITE_PNG_COMPRESSION, 3])

        depth = easy_cmap(outputs['depth'][0])  # C, H, W
        depth = depth.permute(1, 2, 0)
        depth = depth.detach().cpu().numpy()
        depth = (depth * 255).astype(np.uint8)
        depth = cv2.cvtColor(depth, cv2.COLOR_RGB2BGR)
        cv2.imwrite(os.path.join(eval_results_path, f'pred_depth_150.png'), depth, [cv2.IMWRITE_PNG_COMPRESSION, 3])

        dy_render = sugar.render_image_3d_gaussian_rasterizer(
            nerf_camera=gs_camera,
            p3d_camera=p3d_camera,
            time_idx=None,
            iteration=0,
            render_dynamic_only=True,
            bg_color_channel=None,
            render_canonical=False,
            return_opacities=True,
        )
        dy_rgb = dy_render['image'].clamp(0, 1)
        dy_rgb = dy_rgb.permute(1, 2, 0)
        dy_rgb = dy_rgb.detach().cpu().numpy()
        dy_rgb = (dy_rgb * 255).astype(np.uint8)
        dy_rgb = cv2.cvtColor(dy_rgb, cv2.COLOR_RGB2BGR)
        cv2.imwrite(os.path.join(eval_results_path, f'pred_dy_150.png'), dy_rgb, [cv2.IMWRITE_PNG_COMPRESSION, 3])

        st_render = sugar.render_image_3d_gaussian_rasterizer(
            nerf_camera=gs_camera,
            p3d_camera=p3d_camera,
            time_idx=None,
            iteration=0,
            render_static_only=True,
            bg_color_channel=None,
            render_canonical=False,
            return_opacities=True,
        )
        st_rgb = st_render['image'].clamp(0, 1)
        st_rgb = st_rgb.permute(1, 2, 0)
        st_rgb = st_rgb.detach().cpu().numpy()
        st_rgb = (st_rgb * 255).astype(np.uint8)
        st_rgb = cv2.cvtColor(st_rgb, cv2.COLOR_RGB2BGR)
        cv2.imwrite(os.path.join(eval_results_path, f'pred_st_150.png'), st_rgb, [cv2.IMWRITE_PNG_COMPRESSION, 3])

        sugar.save_ply(eval_results_path, save_type='all')
        print('finish')


def sd_gaussian_fps(args, dymodelparams, dyoptimizationparams, dypipelineparams):
    from edgegaussian_scene.decouple_gaussian_model import SuGaR
    CONSOLE = Console(width=120)

    stage1_path = os.path.join(args.output_dir, 'sd_gs', args.model_path.split("/")[-1], args.exp_name)

    frame_idx = [math.ceil(args.time_duration[0] * 30), math.ceil(args.time_duration[1] * 30)]
    dir_name = f"frame_{frame_idx[0]}_to_{frame_idx[1]}"

    # output
    eval_results_path = os.path.join(stage1_path, 'results')
    os.makedirs(eval_results_path, exist_ok=True)

    # ====================Load NeRF model and training data====================
    # Load dataset
    CONSOLE.print(f"Loading config {args.model_path}...")
    time_duration = [0.0, 10.0]
    dymodelparams.vr = True
    nerfmodel = FourDSHGaussianSplattingWrapper(
        source_path=args.source_path,
        output_path=args.model_path,
        pipeline=args.rdpip,
        model_params=dymodelparams,
        pipeline_params=dypipelineparams,
        opt_params=dyoptimizationparams,
        time_ordered=True,  # loading all images in timestamp-by-timestamp
        duration=time_duration,
        rot_4d=args.rot_4d,
        force_sh_3d=args.force_sh_3d,
        num_pts=args.num_pts,
        num_pts_ratio=args.num_pts_ratio,
    )
    testing_dataset = nerfmodel.test_cam_dataset

    # ====================Initialize SuGaR model====================
    aabb, saabb = None, None

    ckpt_path = os.path.join(stage1_path, 'best.pt')
    assert os.path.exists(ckpt_path), f"the ckpt of stage1 model not found in {ckpt_path}"
    checkpoint = torch.load(ckpt_path, map_location='cuda')
    if 'aabb' in checkpoint.keys():
        aabb = checkpoint['aabb']
    if 'saabb' in checkpoint.keys():
        saabb = checkpoint['saabb']
    state_dict = checkpoint['state_dict']
    points = state_dict['_points'].float().cuda()
    features_dc = SH2RGB(state_dict['_features_dc'].squeeze(dim=1)).float()

    dy_points = state_dict['_dy_points'].float().cuda()
    dy_colors = SH2RGB(state_dict['_dy_features_dc'].squeeze(dim=1)).float()

    args.rdpip = "test_ours_3dgs"
    # args.rgbfunction = args.rgbfunction + '+hsg+deformation3'  # kplane, nerf2mesh
    sugar = SuGaR(
        nerfmodel=nerfmodel,
        rgbfunction=args.rgbfunction,
        pipeline=args.rdpip,
        points=points,
        colors=features_dc,
        time_duration=args.time_duration,
        deformation_method=args.deformation_method,
        dy_colors=dy_colors,
        dy_points=dy_points,
        initialize=False,
        sh_levels=3,
        learnable_positions=True,
        triangle_scale=1,
        keep_track_of_knn=False,
        knn_to_track=0,
        freeze_gaussians=False,
        surface_mesh_to_bind=None,
        surface_mesh_thickness=None,
        learn_surface_mesh_positions=True,
        learn_surface_mesh_opacity=False,
        learn_surface_mesh_scales=True,
        n_gaussians_per_surface_triangle=1,
    )

    load_result = sugar.load_state_dict(state_dict, strict=True)
    sugar.active_sh_level = 3

    if aabb is None:
        xyz_max = nerfmodel.pcd.points.max(axis=0)
        xyz_min = nerfmodel.pcd.points.min(axis=0)
    else:
        xyz_max = aabb[0]
        xyz_min = aabb[1]
    sugar.dy_gs_predictor.deformation.deformation_net.set_aabb(xyz_max, xyz_min)

    sugar.eval()

    bg_color = torch.Tensor([0.0, 0.0, 0.0]).to('cuda')
    times = []

    testing_dataset.set_image_loader(load_image=False)
    with torch.no_grad():
        views = []
        for i in tqdm(range(300), desc='loading cam'):
            timestamp = nerfmodel.timestamps[i]
            testing_dataset.set_timestamp(timestamp=timestamp)
            gt_image, gs_camera, p3d_camera = testing_dataset[0]
            if i == 0:
                print(gs_camera.image_width, gs_camera.image_height)

            views.append(gs_camera)

        for _ in range(3):
            for idx, view in enumerate(tqdm(views, desc="timing ")):
                view = view.cuda()
                outputs = sugar.dynamic_gaussian_rasterizer(
                    nerf_camera=view,
                    p3d_camera=p3d_camera,
                    time_idx=None,
                    iteration=0,
                    bg_color=bg_color,
                    pred_st_color=False,
                    render_canonical=False,
                    return_opacities=True,
                )
                if idx > 30:
                    times.append(outputs['duration'])
        print("render_latency : {:>12.7f}".format(np.mean(np.array(times))))


def dy_gaussian_fps(args, dymodelparams, dyoptimizationparams, dypipelineparams):
    from edgegaussian_scene.poly_mlp_decouple_model import SuGaR
    CONSOLE = Console(width=120)

    stage1_path = os.path.join(args.output_dir, 'sd_gs', args.model_path.split("/")[-1], args.exp_name)
    surface_mesh_to_bind_full_path = os.path.join(stage1_path, 'level03_decim300000_depth10.ply')
    assert os.path.exists(surface_mesh_to_bind_full_path), f"ply file not found at {surface_mesh_to_bind_full_path}!"
    CONSOLE.print(f'Loading mesh to bind to: {surface_mesh_to_bind_full_path}...')
    o3d_mesh = o3d.io.read_triangle_mesh(surface_mesh_to_bind_full_path)

    stage2_checkpoint_path = os.path.join(args.output_dir, 'sd_gs_mesh', args.model_path.split("/")[-1], args.refined_name)

    # load obj
    obj_path = os.path.join(stage2_checkpoint_path, 'mesh.obj')
    p3d_mesh = load_objs_as_meshes([obj_path], device='cuda')

    v = p3d_mesh.verts_list()[0].cuda()
    f = p3d_mesh.faces_list()[0].int().cuda()
    tex_cls = p3d_mesh.textures
    vt = tex_cls.verts_uvs_list()[0].cuda()
    ft = tex_cls.faces_uvs_list()[0].int().cuda()

    # output
    eval_results_path = os.path.join(stage2_checkpoint_path, 'vr-results')
    os.makedirs(os.path.join(eval_results_path, 'image'), exist_ok=True)
    os.makedirs(os.path.join(eval_results_path, 'alpha'), exist_ok=True)

    # ====================Load NeRF model and training data====================
    # Load dataset
    CONSOLE.print(f"Loading config {args.model_path}...")
    time_duration = [0.0, 10.0]
    nerfmodel = FourDSHGaussianSplattingWrapper(
        source_path=args.source_path,
        output_path=args.model_path,
        pipeline=args.rdpip,
        model_params=dymodelparams,
        pipeline_params=dypipelineparams,
        opt_params=dyoptimizationparams,
        time_ordered=True,  # loading all images in timestamp-by-timestamp
        duration=time_duration,
        rot_4d=args.rot_4d,
        force_sh_3d=args.force_sh_3d,
        num_pts=args.num_pts,
        num_pts_ratio=args.num_pts_ratio,
    )
    testing_dataset = nerfmodel.test_cam_dataset

    # ====================Initialize SuGaR model====================
    aabb, saabb = None, None

    ckpt_path = os.path.join(stage2_checkpoint_path, 'best.pt')
    assert os.path.exists(ckpt_path), f"the ckpt of stage2 model not found in {ckpt_path}"
    checkpoint = torch.load(ckpt_path, map_location='cuda')
    if 'aabb' in checkpoint.keys():
        aabb = checkpoint['aabb']
    if 'saabb' in checkpoint.keys():
        saabb = checkpoint['saabb']
    state_dict = checkpoint['state_dict']
    dy_points = state_dict['_dy_points'].float().cuda()
    dy_colors = SH2RGB(state_dict['_dy_features_dc'].squeeze(dim=1)).float()

    if args.test_type == 'vr':
        args.rdpip = 'train_ours_3dsh'

    args.rgbfunction = args.rgbfunction + '+hsg+deformation3'  # kplane, nerf2mesh
    sugar = SuGaR(
        nerfmodel=nerfmodel,
        rgbfunction=args.rgbfunction,
        pipeline=args.rdpip,
        points=torch.zeros(1),
        colors=torch.zeros(1),
        times=None,
        time_duration=args.time_duration,
        deformation_method=args.deformation_method,
        dy_colors=dy_colors,
        dy_points=dy_points,
        initialize=False,
        render_mesh=False,
        render_both=True,
        render_mesh_by_nvdiffrast=True,
        sh_levels=3,
        triangle_scale=1,
        keep_track_of_knn=False,
        knn_to_track=0,
        beta_mode=None,
        freeze_gaussians=False,
        surface_mesh_to_bind=o3d_mesh,
        surface_mesh_thickness=None,
        learn_surface_mesh_positions=True,
        learn_surface_mesh_opacity=False,
        learn_surface_mesh_scales=True,
        n_gaussians_per_surface_triangle=1,
    )

    load_result = sugar.load_state_dict(state_dict, strict=True)

    if aabb is None:
        xyz_max = nerfmodel.pcd.points.max(axis=0)
        xyz_min = nerfmodel.pcd.points.min(axis=0)
    else:
        xyz_max = aabb[0]
        xyz_min = aabb[1]
    sugar.dy_gs_predictor.deformation.deformation_net.set_aabb(xyz_max, xyz_min)
    sxyz_max, sxyz_min = None, None
    if hasattr(sugar.color_field, 'hex_encoder'):
        if saabb is None:
            sxyz_max = sugar._points.max(axis=0).values
            sxyz_max = sxyz_max.detach().cpu().numpy()
            sxyz_min = sugar._points.min(axis=0).values
            sxyz_min = sxyz_min.detach().cpu().numpy()
        else:
            sxyz_max = saabb[0]
            sxyz_min = saabb[1]
        sugar.color_field.hex_encoder.encoder.set_aabb(sxyz_max, sxyz_min)

    CONSOLE.print(f'SuGaR model has been initialized.')

    sugar.eval()

    bg_color = torch.Tensor([0.0, 0.0, 0.0]).to('cuda')
    times = []
    time1 = []
    with torch.no_grad():
        views = []
        for i in tqdm(range(300), desc='loading cam'):
            timestamp = nerfmodel.timestamps[i]
            testing_dataset.set_timestamp(timestamp=timestamp)
            gt_image, gs_camera, p3d_camera = testing_dataset[0]
            assert gs_camera.image_width == 1832
            if args.test_type == 'vr':
                dy_gs_outputs = sugar.render_image_3d_gaussian_rasterizer(
                    nerf_camera=gs_camera.cuda(),
                    p3d_camera=p3d_camera,
                    time_idx=None,
                    iteration=None,
                    verbose=False,
                    bg_color_channel=None,
                    render_canonical=False,
                    pred_position=True,
                    pred_st_color=False,
                    render_static_only=False,
                    render_dynamic_only=True,
                    return_colors=True
                )

                dynamic_img = dy_gs_outputs["image"].clamp(0, 1)
                dynamic_img = dynamic_img.permute(1, 2, 0)
                dynamic_img_right = dynamic_img.clone()
                dynamic_img = torch.cat((dynamic_img, dynamic_img_right), dim=1)
                dynamic_img = dynamic_img.detach().cpu().numpy()
                dynamic_img = (dynamic_img * 255).astype(np.uint8)
                dynamic_img = cv2.cvtColor(dynamic_img, cv2.COLOR_RGB2BGR)
                cv2.imwrite(os.path.join(eval_results_path, 'image', f'dynamic_{i:04d}.png'), dynamic_img, [cv2.IMWRITE_PNG_COMPRESSION, 0])

                blending = 1 - dy_gs_outputs["alpha"].clamp(0, 1)
                dynamic_img = torch.cat([blending] * 3, dim=0)
                dynamic_img = dynamic_img.permute(1, 2, 0)
                dynamic_img_right = dynamic_img.clone()
                dynamic_img = torch.cat((dynamic_img, dynamic_img_right), dim=1)
                dynamic_img = dynamic_img.detach().cpu().numpy()
                dynamic_img = (dynamic_img * 255).astype(np.uint8)
                dynamic_img = cv2.cvtColor(dynamic_img, cv2.COLOR_RGB2BGR)
                cv2.imwrite(os.path.join(eval_results_path, 'alpha', f'alpha_{i:04d}.png'), dynamic_img, [cv2.IMWRITE_PNG_COMPRESSION, 0])

            views.append(gs_camera)
        if args.test_type == 'fps':
            for _ in range(3):
                for idx, view in enumerate(tqdm(views, desc="timing ")):
                    view = view.cuda()
                    outputs = sugar.dynamic_gaussian_rasterizer(
                        nerf_camera=view,
                        p3d_camera=p3d_camera,
                        time_idx=None,
                        iteration=0,
                        bg_color=bg_color,
                        pred_st_color=False,
                        render_canonical=False,
                        return_opacities=True,
                    )
                    if idx > 30:
                        times.append(outputs['duration'])
            print("render_latency : {:>12.7f}".format(np.mean(np.array(times))))


def hybrid_mesh_gs_fps(args, dymodelparams, dyoptimizationparams, dypipelineparams):
    import time
    from edgegaussian_scene.poly_mlp_decouple_model import SuGaR
    CONSOLE = Console(width=120)

    stage1_path = os.path.join(args.output_dir, 'sd_gs', args.model_path.split("/")[-1], args.exp_name)
    surface_mesh_to_bind_full_path = os.path.join(stage1_path, 'level03_decim300000_depth10.ply')
    assert os.path.exists(surface_mesh_to_bind_full_path), f"ply file not found at {surface_mesh_to_bind_full_path}!"
    CONSOLE.print(f'Loading mesh to bind to: {surface_mesh_to_bind_full_path}...')
    o3d_mesh = o3d.io.read_triangle_mesh(surface_mesh_to_bind_full_path)

    stage2_checkpoint_path = os.path.join(args.output_dir, 'sd_gs_mesh', args.model_path.split("/")[-1], args.refined_name)

    # load obj
    obj_path = os.path.join(stage2_checkpoint_path, 'mesh.obj')
    p3d_mesh = load_objs_as_meshes([obj_path], device='cuda')

    v = p3d_mesh.verts_list()[0].cuda()
    f = p3d_mesh.faces_list()[0].int().cuda()
    tex_cls = p3d_mesh.textures
    vt = tex_cls.verts_uvs_list()[0].cuda()
    ft = tex_cls.faces_uvs_list()[0].int().cuda()

    # output
    eval_results_path = os.path.join(stage2_checkpoint_path, 'vr-results')
    os.makedirs(os.path.join(eval_results_path, 'full'), exist_ok=True)

    # ====================Load NeRF model and training data====================
    # Load dataset
    CONSOLE.print(f"Loading config {args.model_path}...")
    time_duration = [0.0, 10.0]
    nerfmodel = FourDSHGaussianSplattingWrapper(
        source_path=args.source_path,
        output_path=args.model_path,
        pipeline=args.rdpip,
        model_params=dymodelparams,
        pipeline_params=dypipelineparams,
        opt_params=dyoptimizationparams,
        time_ordered=True,  # loading all images in timestamp-by-timestamp
        duration=time_duration,
        rot_4d=args.rot_4d,
        force_sh_3d=args.force_sh_3d,
        num_pts=args.num_pts,
        num_pts_ratio=args.num_pts_ratio,
    )
    testing_dataset = nerfmodel.test_cam_dataset

    # ====================Initialize SuGaR model====================
    aabb, saabb = None, None

    ckpt_path = os.path.join(stage2_checkpoint_path, 'best.pt')
    assert os.path.exists(ckpt_path), f"the ckpt of stage2 model not found in {ckpt_path}"
    checkpoint = torch.load(ckpt_path, map_location='cuda')
    if 'aabb' in checkpoint.keys():
        aabb = checkpoint['aabb']
    if 'saabb' in checkpoint.keys():
        saabb = checkpoint['saabb']
    state_dict = checkpoint['state_dict']
    dy_points = state_dict['_dy_points'].float().cuda()
    dy_colors = SH2RGB(state_dict['_dy_features_dc'].squeeze(dim=1)).float()

    if args.test_type == 'vr':
        args.rdpip = 'train_ours_3dsh'

    args.rgbfunction = args.rgbfunction + '+hsg+deformation3'  # kplane, nerf2mesh
    sugar = SuGaR(
        nerfmodel=nerfmodel,
        rgbfunction=args.rgbfunction,
        pipeline=args.rdpip,
        points=torch.zeros(1),
        colors=torch.zeros(1),
        times=None,
        time_duration=args.time_duration,
        deformation_method=args.deformation_method,
        dy_colors=dy_colors,
        dy_points=dy_points,
        initialize=False,
        render_mesh=False,
        render_both=True,
        render_mesh_by_nvdiffrast=True,
        sh_levels=3,
        triangle_scale=1,
        keep_track_of_knn=False,
        knn_to_track=0,
        beta_mode=None,
        freeze_gaussians=False,
        surface_mesh_to_bind=o3d_mesh,
        surface_mesh_thickness=None,
        learn_surface_mesh_positions=True,
        learn_surface_mesh_opacity=False,
        learn_surface_mesh_scales=True,
        n_gaussians_per_surface_triangle=1,
    )

    load_result = sugar.load_state_dict(state_dict, strict=True)

    if aabb is None:
        xyz_max = nerfmodel.pcd.points.max(axis=0)
        xyz_min = nerfmodel.pcd.points.min(axis=0)
    else:
        xyz_max = aabb[0]
        xyz_min = aabb[1]
    sugar.dy_gs_predictor.deformation.deformation_net.set_aabb(xyz_max, xyz_min)
    sxyz_max, sxyz_min = None, None
    if hasattr(sugar.color_field, 'hex_encoder'):
        if saabb is None:
            sxyz_max = sugar._points.max(axis=0).values
            sxyz_max = sxyz_max.detach().cpu().numpy()
            sxyz_min = sugar._points.min(axis=0).values
            sxyz_min = sxyz_min.detach().cpu().numpy()
        else:
            sxyz_max = saabb[0]
            sxyz_min = saabb[1]
        sugar.color_field.hex_encoder.encoder.set_aabb(sxyz_max, sxyz_min)

    CONSOLE.print(f'SuGaR model has been initialized.')

    sugar.eval()

    all_textures = []
    for quantize_timestamp in np.arange(0, 10, 1):
        albedo_path = os.path.join(stage2_checkpoint_path, f'color_{quantize_timestamp}.jpg')
        tex = load_image_as_texture(albedo_path)
        all_textures.append(tex)

    bg_color = torch.Tensor([0.0, 0.0, 0.0]).to('cuda')
    times = []
    time1 = []
    with torch.no_grad():
        views = []
        for i in tqdm(range(300), desc='loading cam'):
            timestamp = nerfmodel.timestamps[i]
            testing_dataset.set_timestamp(timestamp=timestamp)
            gt_image, gs_camera, p3d_camera = testing_dataset[0]
            assert gs_camera.image_width == 1832
            views.append(gs_camera)

            # render vr results
            if args.test_type == 'vr':
                dy_gs_outputs = sugar.render_image_3d_gaussian_rasterizer(
                    nerf_camera=gs_camera.cuda(),
                    p3d_camera=p3d_camera,
                    time_idx=None,
                    iteration=None,
                    verbose=False,
                    bg_color_channel=None,
                    render_canonical=False,
                    pred_position=True,
                    pred_st_color=False,
                    render_static_only=False,
                    render_dynamic_only=True,
                    return_colors=True
                )

                # render static image
                quantize_timestamp = math.floor(timestamp)
                texture_maps = [all_textures[quantize_timestamp]]
                static_img = sugar.render_static_image_from_obj(gs_camera.cuda(), v, f, vt, ft, texture_maps, shading='albedo')
                hy_pred_rgb = dy_gs_outputs["image"] + (1 - dy_gs_outputs["alpha"]) * static_img
                hy_pred_rgb = hy_pred_rgb.clamp(0, 1)
                hy_pred_rgb = hy_pred_rgb.permute(1, 2, 0)

                _hy_pred_rgb = hy_pred_rgb.detach().cpu().numpy()
                _hy_pred_rgb = (_hy_pred_rgb * 255).astype(np.uint8)
                _hy_pred_rgb = cv2.cvtColor(_hy_pred_rgb[..., :3], cv2.COLOR_RGB2BGR)  # albedo
                cv2.imwrite(os.path.join(eval_results_path, 'full', f'half_{i:04d}.png'), _hy_pred_rgb, [cv2.IMWRITE_PNG_COMPRESSION, 3])

                # simulate vr frames
                hy_pred_rgb_right = hy_pred_rgb.clone()
                hy_pred_rgb = torch.cat((hy_pred_rgb, hy_pred_rgb_right), dim=1)
                # save
                hy_pred_rgb = hy_pred_rgb.detach().cpu().numpy()
                hy_pred_rgb = (hy_pred_rgb * 255).astype(np.uint8)
                hy_pred_rgb = cv2.cvtColor(hy_pred_rgb[..., :3], cv2.COLOR_RGB2BGR)  # albedo
                cv2.imwrite(os.path.join(eval_results_path, 'full', f'full_{i:04d}.png'), hy_pred_rgb, [cv2.IMWRITE_PNG_COMPRESSION, 3])

        if args.test_type == 'fps':
            for _ in range(3):
                for idx, view in enumerate(tqdm(views, desc="timing ")):
                    view = view.cuda()
                    outputs = sugar.dynamic_gaussian_rasterizer(
                        nerf_camera=view,
                        p3d_camera=p3d_camera,
                        time_idx=None,
                        iteration=0,
                        bg_color=bg_color,
                        pred_st_color=False,
                        render_canonical=False,
                        return_opacities=True,
                    )
                    torch.cuda.synchronize()
                    t0 = time.time()
                    texture_maps = [all_textures[0]]
                    static_img = sugar.render_static_image_from_obj(gs_camera.cuda(), v, f, vt, ft, texture_maps, shading='albedo')
                    torch.cuda.synchronize()
                    duration = time.time() - t0
                    if idx > 50:
                        times.append(outputs['duration'])
                        time1.append(duration)
            print("render_dy_latency : {:>12.7f}".format(np.mean(np.array(times))))
            print("render_st_latency : {:>12.7f}".format(np.mean(np.array(time1))))


def dy_gaussian_fps_ply(args, dymodelparams, dyoptimizationparams, dypipelineparams):
    from edgegaussian_scene.poly_mlp_decouple_model import SuGaR
    CONSOLE = Console(width=120)

    stage1_path = os.path.join(args.output_dir, 'sd_gs', args.model_path.split("/")[-1], args.exp_name)
    surface_mesh_to_bind_full_path = os.path.join(stage1_path, 'level03_decim300000_depth10.ply')
    assert os.path.exists(surface_mesh_to_bind_full_path), f"ply file not found at {surface_mesh_to_bind_full_path}!"
    CONSOLE.print(f'Loading mesh to bind to: {surface_mesh_to_bind_full_path}...')
    o3d_mesh = o3d.io.read_triangle_mesh(surface_mesh_to_bind_full_path)

    stage2_checkpoint_path = os.path.join(args.output_dir, 'sd_gs_mesh', args.model_path.split("/")[-1], args.refined_name)

    # ====================Load NeRF model and training data====================
    # Load dataset
    CONSOLE.print(f"Loading config {args.model_path}...")
    time_duration = [0.0, 10.0]
    nerfmodel = FourDSHGaussianSplattingWrapper(
        source_path=args.source_path,
        output_path=args.model_path,
        pipeline=args.rdpip,
        model_params=dymodelparams,
        pipeline_params=dypipelineparams,
        opt_params=dyoptimizationparams,
        time_ordered=True,  # loading all images in timestamp-by-timestamp
        duration=time_duration,
        rot_4d=args.rot_4d,
        force_sh_3d=args.force_sh_3d,
        num_pts=args.num_pts,
        num_pts_ratio=args.num_pts_ratio,
    )
    testing_dataset = nerfmodel.test_cam_dataset

    # ====================Initialize SuGaR model====================
    aabb, saabb = None, None

    # ply_path = '/home/kzh/3DGS/3DGStream/output/cook_spinach/point_cloud/iteration_10000/point_cloud.ply'
    # plydata = PlyData.read(ply_path)
    #
    # xyz = np.stack((np.asarray(plydata.elements[0]["x"]),
    #                 np.asarray(plydata.elements[0]["y"]),
    #                 np.asarray(plydata.elements[0]["z"])), axis=1)
    # opacities = np.asarray(plydata.elements[0]["opacity"])[..., np.newaxis]
    #
    # features_dc = np.zeros((xyz.shape[0], 3, 1))
    # features_dc[:, 0, 0] = np.asarray(plydata.elements[0]["f_dc_0"])
    # features_dc[:, 1, 0] = np.asarray(plydata.elements[0]["f_dc_1"])
    # features_dc[:, 2, 0] = np.asarray(plydata.elements[0]["f_dc_2"])
    #
    # extra_f_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("f_rest_")]
    # extra_f_names = sorted(extra_f_names, key=lambda x: int(x.split('_')[-1]))
    # assert len(extra_f_names) == 3 * (3 + 1) ** 2 - 3
    # features_extra = np.zeros((xyz.shape[0], len(extra_f_names)))
    # for idx, attr_name in enumerate(extra_f_names):
    #     features_extra[:, idx] = np.asarray(plydata.elements[0][attr_name])
    # # Reshape (P,F*SH_coeffs) to (P, F, SH_coeffs except DC)
    # features_extra = features_extra.reshape((features_extra.shape[0], 3, (3 + 1) ** 2 - 1))
    #
    # scale_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("scale_")]
    # scale_names = sorted(scale_names, key=lambda x: int(x.split('_')[-1]))
    # scales = np.zeros((xyz.shape[0], len(scale_names)))
    # for idx, attr_name in enumerate(scale_names):
    #     scales[:, idx] = np.asarray(plydata.elements[0][attr_name])
    #
    # rot_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("rot")]
    # rot_names = sorted(rot_names, key=lambda x: int(x.split('_')[-1]))
    # rots = np.zeros((xyz.shape[0], len(rot_names)))
    # for idx, attr_name in enumerate(rot_names):
    #     rots[:, idx] = np.asarray(plydata.elements[0][attr_name])
    #
    # xyz = torch.tensor(xyz, dtype=torch.float, device="cuda")
    # f_dc = torch.tensor(features_dc, dtype=torch.float, device="cuda").transpose(1, 2)
    # f_rest = torch.tensor(features_extra, dtype=torch.float, device="cuda").transpose(1, 2)
    # opacity = torch.tensor(opacities, dtype=torch.float, device="cuda")
    # scaling = torch.tensor(scales, dtype=torch.float, device="cuda")
    # rotation = torch.tensor(rots, dtype=torch.float, device="cuda")

    ckpt_path = os.path.join(stage2_checkpoint_path, 'best.pt')
    assert os.path.exists(ckpt_path), f"the ckpt of stage2 model not found in {ckpt_path}"
    checkpoint = torch.load(ckpt_path, map_location='cuda')
    if 'aabb' in checkpoint.keys():
        aabb = checkpoint['aabb']
    if 'saabb' in checkpoint.keys():
        saabb = checkpoint['saabb']
    state_dict = checkpoint['state_dict']

    # state_dict['_dy_points'] = xyz
    # state_dict['_dy_densities'] = opacity
    # state_dict['_dy_scales'] = scaling
    # state_dict['_dy_quaternions'] = rotation
    # state_dict['_dy_features_dc'] = f_dc
    # state_dict['_dy_features_rest'] = f_rest

    stage1_ckpt = torch.load('/home/kzh/3DGS/Work2-results/Ours/sd_gs_new/cook_spinach/estim01_sdfnorm02_all_1/best_avg.pt', map_location='cuda')
    state_dict['_dy_points'] = stage1_ckpt['state_dict']['_dy_points']
    state_dict['_dy_densities'] = stage1_ckpt['state_dict']['_dy_densities']
    state_dict['_dy_scales'] = stage1_ckpt['state_dict']['_dy_scales']
    state_dict['_dy_quaternions'] = stage1_ckpt['state_dict']['_dy_quaternions']
    state_dict['_dy_features_dc'] = stage1_ckpt['state_dict']['_dy_features_dc']
    state_dict['_dy_features_rest'] = stage1_ckpt['state_dict']['_dy_features_rest']

    dy_points = state_dict['_dy_points'].float().cuda()
    dy_colors = SH2RGB(state_dict['_dy_features_dc'].squeeze(dim=1)).float()

    if args.test_type == 'vr':
        args.rdpip = 'train_ours_3dsh'

    args.rgbfunction = args.rgbfunction + '+hsg+deformation3'  # kplane, nerf2mesh
    sugar = SuGaR(
        nerfmodel=nerfmodel,
        rgbfunction=args.rgbfunction,
        pipeline=args.rdpip,
        points=torch.zeros(1),
        colors=torch.zeros(1),
        times=None,
        time_duration=args.time_duration,
        deformation_method=args.deformation_method,
        dy_colors=dy_colors,
        dy_points=dy_points,
        initialize=False,
        render_mesh=False,
        render_both=True,
        render_mesh_by_nvdiffrast=True,
        sh_levels=3,
        triangle_scale=1,
        keep_track_of_knn=False,
        knn_to_track=0,
        beta_mode=None,
        freeze_gaussians=False,
        surface_mesh_to_bind=o3d_mesh,
        surface_mesh_thickness=None,
        learn_surface_mesh_positions=True,
        learn_surface_mesh_opacity=False,
        learn_surface_mesh_scales=True,
        n_gaussians_per_surface_triangle=1,
    )

    load_result = sugar.load_state_dict(state_dict, strict=True)

    if aabb is None:
        xyz_max = nerfmodel.pcd.points.max(axis=0)
        xyz_min = nerfmodel.pcd.points.min(axis=0)
    else:
        xyz_max = aabb[0]
        xyz_min = aabb[1]
    sugar.dy_gs_predictor.deformation.deformation_net.set_aabb(xyz_max, xyz_min)
    sxyz_max, sxyz_min = None, None
    if hasattr(sugar.color_field, 'hex_encoder'):
        if saabb is None:
            sxyz_max = sugar._points.max(axis=0).values
            sxyz_max = sxyz_max.detach().cpu().numpy()
            sxyz_min = sugar._points.min(axis=0).values
            sxyz_min = sxyz_min.detach().cpu().numpy()
        else:
            sxyz_max = saabb[0]
            sxyz_min = saabb[1]
        sugar.color_field.hex_encoder.encoder.set_aabb(sxyz_max, sxyz_min)

    CONSOLE.print(f'SuGaR model has been initialized.')

    sugar.eval()

    bg_color = torch.Tensor([0.0, 0.0, 0.0]).to('cuda')
    times = []
    time1 = []
    with torch.no_grad():
        views = []
        for i in tqdm(range(300), desc='loading cam'):
            timestamp = nerfmodel.timestamps[i]
            testing_dataset.set_timestamp(timestamp=timestamp)
            gt_image, gs_camera, p3d_camera = testing_dataset[0]
            assert gs_camera.image_width == 1832

            views.append(gs_camera)
        if args.test_type == 'fps':
            for _ in range(3):
                for idx, view in enumerate(tqdm(views, desc="timing ")):
                    view = view.cuda()
                    outputs = sugar.dynamic_gaussian_rasterizer(
                        nerf_camera=view,
                        p3d_camera=p3d_camera,
                        time_idx=None,
                        iteration=0,
                        bg_color=bg_color,
                        pred_st_color=False,
                        render_canonical=False,
                        return_opacities=True,
                    )
                    if idx > 30:
                        times.append(outputs['duration'])
                    elif idx == 0:
                        dynamic_img = outputs["image"].clamp(0, 1)
                        dynamic_img = dynamic_img.permute(1, 2, 0)
                        dynamic_img_right = dynamic_img.clone()
                        dynamic_img = torch.cat((dynamic_img, dynamic_img_right), dim=1)
                        dynamic_img = dynamic_img.detach().cpu().numpy()
                        dynamic_img = (dynamic_img * 255).astype(np.uint8)
                        dynamic_img = cv2.cvtColor(dynamic_img, cv2.COLOR_RGB2BGR)
                        cv2.imwrite(os.path.join('/home/kzh/3DGS/3DGStream/output/cook_spinach/point_cloud/iteration_10000', f'dynamic_{i:04d}.png'), dynamic_img,
                                    [cv2.IMWRITE_PNG_COMPRESSION, 3])
            print("render_latency : {:>12.7f}".format(np.mean(np.array(times))))


def encode_latency(args, dymodelparams, dyoptimizationparams, dypipelineparams):
    import glob
    import ffmpeg
    import time

    work_path = os.path.join(args.output_dir, 'sd_gs_mesh', args.model_path.split("/")[-1], args.refined_name, 'vr-results', 'image')
    image_names = glob.glob(os.path.join(work_path, "single_dynamic_0[0-9][0-9][0-9].png"))
    image_names = sorted(image_names)

    images = []
    for image_name in image_names:
        image_path = os.path.join(work_path, image_name)
        image = cv2.imread(image_path)
        # image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        images.append(image)

    _image0 = images[0]
    h, w, c = _image0.shape
    input_stream = ffmpeg.input(
            'pipe:',
            format='rawvideo',
            pix_fmt='bgr24',
            s=f'{w}x{h}',
            framerate=30
        )

    output_video_path = os.path.join(work_path, 'half.mp4')
    output_stream = input_stream.output(
        output_video_path,
        vcodec='hevc_nvenc',
        b='5M',
        preset='llhp',
        pix_fmt='yuv420p',
    )

    encode_start_time = time.time()
    process = None  # 初始化 process 变量
    try:
        process = output_stream.run_async(pipe_stdin=True, overwrite_output=True)

        for idx, image in enumerate(images):
            process.stdin.write(image.tobytes())

        encode_end_time = time.time()

        process.stdin.close()
        process.wait()
    except ffmpeg.Error as e:
        print(f"FFmpeg 命令执行失败：")
        print(f"stdout: {e.stdout.decode('utf8')}")
        print(f"stderr: {e.stderr.decode('utf8')}")
        # 如果进程还在运行，尝试终止它
        if process and process.poll() is None:
            print("终止FFmpeg进程...")
            process.terminate()
        raise
    except Exception as e:
        print(f"发生其他错误：{e}")
        if process and process.poll() is None:
            print("终止FFmpeg进程...")
            process.terminate()
        raise

    print("encoding_latency: {:>12.7f} ms".format((encode_end_time - encode_start_time) / len(images) * 1000))


if __name__ == "__main__":
    args, mp_extract, op_extract, pp_extract = getparser()

    if args.test_type == "nmgs":
        hybrid_neumesh_gs_eval(args, mp_extract, op_extract, pp_extract)
    elif args.test_type == 'mgs':
        hybrid_mesh_gs_eval(args, mp_extract, op_extract, pp_extract)
    elif args.test_type == 'sd':
        sd_gaussian_eval(args, mp_extract, op_extract, pp_extract)
    elif args.test_type == 'sd-fps':
        sd_gaussian_fps(args, mp_extract, op_extract, pp_extract)
    elif args.test_type == 'vr' or args.test_type == 'fps':
        # dy_gaussian_fps(args, mp_extract, op_extract, pp_extract)
        hybrid_mesh_gs_fps(args, mp_extract, op_extract, pp_extract)
        # dy_gaussian_fps_ply(args, mp_extract, op_extract, pp_extract)
    elif args.test_type == 'encoding':
        encode_latency(args, mp_extract, op_extract, pp_extract)
    else:
        print('[ERROR] test_type not matched!')
