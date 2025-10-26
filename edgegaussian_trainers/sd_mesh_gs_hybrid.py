import os
import random
import sys
import time
from random import randint
import math
from collections import OrderedDict

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision.utils import make_grid
from pytorch3d.transforms import quaternion_apply, quaternion_invert
from pytorch3d.ops import knn_points
from pytorch3d.loss import mesh_laplacian_smoothing, mesh_normal_consistency
import open3d as o3d

from rich.console import Console
from rich.progress import Progress, MofNCompleteColumn

from helper_train import getrenderpip
from thirdparty.gaussian_splatting.utils.image_utils import psnr, easy_cmap

from edgegaussian_scene.gs_model import FourDSHGaussianSplattingWrapper
from edgegaussian_scene.edgegaussian_densifier import SD_Stage2Densifier
from edgegaussian_scene.poly_mlp_decouple_model import SuGaR as SD_polymlp
from edgegaussian_scene.edgegaussian_optimizer import OptimizationParams, PNDGaussianOptimizer, Refined_PNDGaussianOptimizer
from edgegaussian_utils.loss_utils import ssim, l1_loss, l1_loss_mask, l2_loss
from edgegaussian_utils.general_utils import create_dir
from edgegaussian_utils.spherical_harmonics import SH2RGB
CONSOLE = Console(width=120)


def logger_eval(logger_type, logger, iteration, loss_dict, testing_iterations, train_dataset, test_dataset, gaussian, renderer,
                render_canonical=False, pred_st_color=False, pred_position=False, shading='full'):
    if logger is not None and logger_type == 'wandb':
        if "L1" in loss_dict:
            logger.log({'train_loss_patches/l1_loss': loss_dict['L1']}, step=iteration)
        if "Lssim" in loss_dict:
            logger.log({'train_loss_patches/ssim_loss': loss_dict['Lssim']}, step=iteration)
        if "mr_L1" in loss_dict:
            logger.log({'train_loss_patches/mrl1_loss': loss_dict['mr_L1']}, step=iteration)
        if "mr_Lssim" in loss_dict:
            logger.log({'train_loss_patches/mrssim_loss': loss_dict['mr_Lssim']}, step=iteration)
        if "dyL1" in loss_dict:
            logger.log({'train_loss_patches/dyl1_loss': loss_dict['dyL1']}, step=iteration)
        logger.log({'train_loss_patches/total_loss': loss_dict['loss']}, step=iteration)
        # logger.log({'train_loss_patches/st_points': gaussian.n_st_points}, step=iteration)
        logger.log({'train_loss_patches/dy_points': gaussian.n_dy_points}, step=iteration)

        if "Ltime" in loss_dict:
            logger.log({'train_loss_patches/time_loss': loss_dict['Ltime'].item()}, step=iteration)
        if "Lentropy" in loss_dict:
            logger.log({'train_loss_patches/entropy_loss': loss_dict['Lentropy'].item()}, step=iteration)
        if "Ltransmittance" in loss_dict:
            logger.log({'train_loss_patches/transmittance_loss': loss_dict['Ltransmittance'].item()}, step=iteration)
        if "Lsdf" in loss_dict:
            logger.log({'train_loss_patches/sdf_loss': loss_dict['Lsdf'].item()}, step=iteration)
        if "Ldensity" in loss_dict:
            logger.log({'train_loss_patches/density_loss': loss_dict['Ldensity'].item()}, step=iteration)
        if "Less" in loss_dict:
            logger.log({'train_loss_patches/ess_loss': loss_dict['Less'].item()}, step=iteration)
        if "Lsbn" in loss_dict:
            logger.log({'train_loss_patches/sbn_loss': loss_dict['Lsbn'].item()}, step=iteration)
        if "Ldist" in loss_dict:
            logger.log({'train_loss_patches/dist_loss': loss_dict['Ldist'].item()}, step=iteration)
        if "Lnormal" in loss_dict:
            logger.log({'train_loss_patches/normal_loss': loss_dict['Lnormal'].item()}, step=iteration)
        if "Ldy_st" in loss_dict:
            logger.log({'train_loss_patches/dy_st_loss': loss_dict['Ldy_st'].item()}, step=iteration)
        if 'Lstst' in loss_dict:
            logger.log({'train_loss_patches/st_st_loss': loss_dict['Lstst'].item()}, step=iteration)
        if "Lscale" in loss_dict:
            logger.log({'train_loss_patches/scale_loss': loss_dict['Lscale'].item()}, step=iteration)
        if "Ltv" in loss_dict:
            logger.log({'train_loss_patches/tv_loss': loss_dict['Ltv'].item()}, step=iteration)
        if "Lspecular" in loss_dict:
            logger.log({'train_loss_patches/specular_loss': loss_dict['Lspecular'].item()}, step=iteration)
        if "Llaplacian" in loss_dict:
            logger.log({'train_loss_patches/laplacian_loss': loss_dict['Llaplacian']}, step=iteration)
    elif logger is not None and logger_type == 'tb':
        logger.add_scalar('train_loss_patches/l1_loss', loss_dict['L1'], iteration)
        logger.add_scalar('train_loss_patches/ssim_loss', loss_dict['Lssim'], iteration)
        logger.add_scalar('train_loss_patches/rgb_loss', loss_dict['Lrgb'], iteration)
        logger.add_scalar('train_loss_patches/total_loss', loss_dict['loss'], iteration)
        logger.add_scalar('train_loss_patches/dy_points', gaussian.n_dy_points, iteration)

        if "Ltime" in loss_dict:
            logger.add_scalar('train_loss_patches/time_loss', loss_dict['Ltime'].item(), iteration)
        if "Lentropy" in loss_dict:
            logger.add_scalar('train_loss_patches/entropy_loss', loss_dict['Lentropy'].item(), iteration)
        if "Ltransmittance" in loss_dict:
            logger.add_scalar('train_loss_patches/transmittance_loss', loss_dict['Ltransmittance'].item(), iteration)
        if "Lsdf" in loss_dict:
            logger.add_scalar('train_loss_patches/sdf_loss', loss_dict['Lsdf'].item(), iteration)
        if "Ldensity" in loss_dict:
            logger.add_scalar('train_loss_patches/density_loss', loss_dict['Ldensity'].item(), iteration)
        if "Less" in loss_dict:
            logger.add_scalar('train_loss_patches/ess_loss', loss_dict['Less'].item(), iteration)
        if "Lsbn" in loss_dict:
            logger.add_scalar('train_loss_patches/sbn_loss', loss_dict['Lsbn'].item(), iteration)
        if "Ldist" in loss_dict:
            logger.add_scalar('train_loss_patches/dist_loss', loss_dict['Ldist'].item(), iteration)
        if "Lnormal" in loss_dict:
            logger.add_scalar('train_loss_patches/normal_loss', loss_dict['Lnormal'].item(), iteration)
        if "Llaplacian" in loss_dict:
            logger.add_scalar('train_loss_patches/laplacian_loss', loss_dict['Llaplacian'], iteration)

    psnr_test_iter = 0.0
    avg_psnr = 0.0
    # Report test and samples of training set
    if iteration in testing_iterations:
    # if iteration == 10:
        validation_configs = ({'name': 'train',
                               'cameras': [train_dataset[idx % len(train_dataset)] for idx in range(5, 30, 5)]},
                              {'name': 'test',
                               'cameras': [test_dataset[idx] for idx in range(len(test_dataset))]})

        psnr_train_eval = 0.0
        for config in validation_configs:
            if config['cameras'] and len(config['cameras']) > 0:
                l1_test = 0.0
                psnr_test = 0.0
                ssim_test = 0.0
                mr_l1_test = 0.0
                mr_psnr_test = 0.0
                mr_ssim_test = 0.0
                for idx, batch_data in enumerate(config['cameras']):
                    gt_image, viewpoint, p3d_camera = batch_data
                    gt_image = gt_image.cuda()
                    viewpoint = viewpoint.cuda()
                    p3d_camera = p3d_camera.cuda()

                    # st_gs_outputs = gaussian.render_image_3d_gaussian_rasterizer(
                    #     nerf_camera=viewpoint,
                    #     p3d_camera=p3d_camera,
                    #     time_idx=None,
                    #     iteration=iteration,
                    #     verbose=False,
                    #     bg_color_channel=None,
                    #     render_canonical=render_canonical,
                    #     pred_st_color=False,
                    #     pred_position=pred_position,
                    #     render_static_only=True,
                    #     render_dynamic_only=False,
                    #     return_opacities=True
                    # )

                    st_gs_outputs = gaussian.render_static_by_2dgs_rasterizer(
                        nerf_camera=viewpoint,
                        p3d_camera=p3d_camera,
                        gsRS=renderer[0],
                        gsRasterizer=renderer[1],
                        pred_position=True
                    )

                    st_gs_image = torch.clamp(st_gs_outputs["image"], 0.0, 1.0)
                    # depth = easy_cmap(render_pkg['depth'][0])
                    # alpha = torch.clamp(render_pkg['alpha'], 0.0, 1.0).repeat(3, 1, 1)

                    dy_gs_outputs = gaussian.render_image_3d_gaussian_rasterizer(
                        nerf_camera=viewpoint,
                        p3d_camera=p3d_camera,
                        time_idx=None,
                        iteration=iteration,
                        verbose=False,
                        bg_color_channel=None,
                        render_canonical=False,
                        pred_st_color=False,
                        render_static_only=False,
                        render_dynamic_only=True,
                        return_colors=True,
                        return_dynamic_gs=False
                    )
                    dy_gs_image = torch.clamp(dy_gs_outputs["image"], 0, 1)
                    image = dy_gs_outputs["image"] + (1 - dy_gs_outputs["alpha"]).repeat(3, 1, 1) * st_gs_image
                    image = torch.clamp(image, 0., 1.)

                    # hybrid renderer
                    mesh_outputs = gaussian.render_image_nvdiffrast(viewpoint, p3d_camera, pred_position=pred_position, shading=shading)
                    mesh_depth = easy_cmap(mesh_outputs['depth'][0])
                    mesh_rgb = torch.clamp(mesh_outputs["image"], 0.0, 1.0)
                    hy_pred_rgb = dy_gs_outputs["image"] + (1 - dy_gs_outputs["alpha"]).repeat(3, 1, 1) * mesh_rgb
                    # hy_pred_rgb = dy_gs_outputs["image"] + mesh_rgb
                    hy_pred_rgb = torch.clamp(hy_pred_rgb, 0.0, 1.0)

                    if logger and (idx % 6 == 0):
                        grid = [gt_image, image, hy_pred_rgb, mesh_rgb, st_gs_image, dy_gs_image]
                        # grid = [gt_image, image, hy_pred_rgb, mesh_rgb, mesh_depth, dy_gs_image]
                        grid = make_grid(grid, nrow=3)
                        if logger_type == 'wandb':
                            logger.log({config['name'] + "_view/{}_gt_vs_render".format(viewpoint.image_name): logger.Image(
                                grid.transpose(0, 1).transpose(1, 2).cpu().numpy())}, step=iteration)
                        elif logger_type == 'tb':
                            logger.add_images(config['name'] + "_view/{}_gt_vs_render".format(viewpoint.image_name), grid[None],
                                              global_step=iteration)

                    l1_test += l1_loss(image, gt_image).mean().double()
                    psnr_test += psnr(image, gt_image).mean().double()
                    ssim_test += ssim(image, gt_image).mean().double()
                    mr_l1_test += l1_loss(hy_pred_rgb, gt_image).mean().double()
                    mr_psnr_test += psnr(hy_pred_rgb, gt_image).mean().double()
                    mr_ssim_test += ssim(hy_pred_rgb, gt_image).mean().double()

                psnr_test /= len(config['cameras'])
                l1_test /= len(config['cameras'])
                ssim_test /= len(config['cameras'])
                mr_l1_test /= len(config['cameras'])
                mr_psnr_test /= len(config['cameras'])
                mr_ssim_test /= len(config['cameras'])

                CONSOLE.print(
                    f"[ITER {iteration}] Evaluating {config['name']}: PSNR {psnr_test:4f} SSIM {ssim_test:4f} mPSNR {mr_psnr_test:4f} mSSIM {mr_ssim_test:4f}")
                if logger_type == 'wandb':
                    logger.log({config['name'] + '/Eval - l1': l1_test}, step=iteration)
                    logger.log({config['name'] + '/Eval - psnr': psnr_test}, step=iteration)
                    logger.log({config['name'] + '/Eval - ssim': ssim_test}, step=iteration)
                    logger.log({config['name'] + '/Eval - mrl1': mr_l1_test}, step=iteration)
                    logger.log({config['name'] + '/Eval - mr_psnr': mr_psnr_test}, step=iteration)
                    logger.log({config['name'] + '/Eval - mr_ssim': mr_ssim_test}, step=iteration)
                elif logger_type == 'tb':
                    logger.add_scalar(config['name'] + '/Eval - l1_loss', l1_test, iteration)
                    logger.add_scalar(config['name'] + '/Eval - psnr', psnr_test, iteration)
                    logger.add_scalar(config['name'] + '/Eval - ssim', ssim_test, iteration)

                if config['name'] == 'test':
                    # psnr_test_iter = psnr_test.item()
                    psnr_test_iter = mr_psnr_test.item()
                if config['name'] == 'train':
                    # psnr_train_eval = psnr_test.item()
                    psnr_train_eval = mr_psnr_test.item()

        avg_psnr = (psnr_test_iter + psnr_train_eval) / 2.
    torch.cuda.empty_cache()
    return psnr_test_iter, avg_psnr


def logger_eval_sequence(logger_type, logger, iteration, local_iteration, loss_dict, testing_iterations, train_dataset, test_dataset, gaussian, renderer,
                         render_canonical=False, pred_st_color=False, pred_position=False, shading='full'):
    if logger is not None and logger_type == 'wandb':
        if "L1" in loss_dict:
            logger.log({'train_loss_patches/l1_loss': loss_dict['L1']}, step=iteration)
        if "Lssim" in loss_dict:
            logger.log({'train_loss_patches/ssim_loss': loss_dict['Lssim']}, step=iteration)
        if "mr_L1" in loss_dict:
            logger.log({'train_loss_patches/mrl1_loss': loss_dict['mr_L1']}, step=iteration)
        if "mr_Lssim" in loss_dict:
            logger.log({'train_loss_patches/mrssim_loss': loss_dict['mr_Lssim']}, step=iteration)
        if "dyL1" in loss_dict:
            logger.log({'train_loss_patches/dyl1_loss': loss_dict['dyL1']}, step=iteration)
        logger.log({'train_loss_patches/total_loss': loss_dict['loss']}, step=iteration)
        # logger.log({'train_loss_patches/st_points': gaussian.n_st_points}, step=iteration)
        # logger.log({'train_loss_patches/dy_points': gaussian.n_dy_points}, step=iteration)

        if "Ltime" in loss_dict:
            logger.log({'train_loss_patches/time_loss': loss_dict['Ltime'].item()}, step=iteration)
        if "Lentropy" in loss_dict:
            logger.log({'train_loss_patches/entropy_loss': loss_dict['Lentropy'].item()}, step=iteration)
        if "Ltransmittance" in loss_dict:
            logger.log({'train_loss_patches/transmittance_loss': loss_dict['Ltransmittance'].item()}, step=iteration)
        if "Lsdf" in loss_dict:
            logger.log({'train_loss_patches/sdf_loss': loss_dict['Lsdf'].item()}, step=iteration)
        if "Ldensity" in loss_dict:
            logger.log({'train_loss_patches/density_loss': loss_dict['Ldensity'].item()}, step=iteration)
        if "Less" in loss_dict:
            logger.log({'train_loss_patches/ess_loss': loss_dict['Less'].item()}, step=iteration)
        if "Lsbn" in loss_dict:
            logger.log({'train_loss_patches/sbn_loss': loss_dict['Lsbn'].item()}, step=iteration)
        if "Ldist" in loss_dict:
            logger.log({'train_loss_patches/dist_loss': loss_dict['Ldist'].item()}, step=iteration)
        if "Lnormal" in loss_dict:
            logger.log({'train_loss_patches/normal_loss': loss_dict['Lnormal'].item()}, step=iteration)
        if "Ldy_st" in loss_dict:
            logger.log({'train_loss_patches/dy_st_loss': loss_dict['Ldy_st'].item()}, step=iteration)
        if 'Lstst' in loss_dict:
            logger.log({'train_loss_patches/st_st_loss': loss_dict['Lstst'].item()}, step=iteration)
        if "Lscale" in loss_dict:
            logger.log({'train_loss_patches/scale_loss': loss_dict['Lscale'].item()}, step=iteration)
        if "Ltv" in loss_dict:
            logger.log({'train_loss_patches/tv_loss': loss_dict['Ltv'].item()}, step=iteration)
        if "Llaplacian" in loss_dict:
            logger.log({'train_loss_patches/laplacian_loss': loss_dict['Llaplacian']}, step=iteration)
    elif logger is not None and logger_type == 'tb':
        logger.add_scalar('train_loss_patches/l1_loss', loss_dict['L1'], iteration)
        logger.add_scalar('train_loss_patches/ssim_loss', loss_dict['Lssim'], iteration)
        logger.add_scalar('train_loss_patches/rgb_loss', loss_dict['Lrgb'], iteration)
        logger.add_scalar('train_loss_patches/total_loss', loss_dict['loss'], iteration)
        # logger.add_scalar('train_loss_patches/dy_points', gaussian.n_dy_points, iteration)

        if "Ltime" in loss_dict:
            logger.add_scalar('train_loss_patches/time_loss', loss_dict['Ltime'].item(), iteration)
        if "Lentropy" in loss_dict:
            logger.add_scalar('train_loss_patches/entropy_loss', loss_dict['Lentropy'].item(), iteration)
        if "Ltransmittance" in loss_dict:
            logger.add_scalar('train_loss_patches/transmittance_loss', loss_dict['Ltransmittance'].item(), iteration)
        if "Lsdf" in loss_dict:
            logger.add_scalar('train_loss_patches/sdf_loss', loss_dict['Lsdf'].item(), iteration)
        if "Ldensity" in loss_dict:
            logger.add_scalar('train_loss_patches/density_loss', loss_dict['Ldensity'].item(), iteration)
        if "Less" in loss_dict:
            logger.add_scalar('train_loss_patches/ess_loss', loss_dict['Less'].item(), iteration)
        if "Lsbn" in loss_dict:
            logger.add_scalar('train_loss_patches/sbn_loss', loss_dict['Lsbn'].item(), iteration)
        if "Ldist" in loss_dict:
            logger.add_scalar('train_loss_patches/dist_loss', loss_dict['Ldist'].item(), iteration)
        if "Lnormal" in loss_dict:
            logger.add_scalar('train_loss_patches/normal_loss', loss_dict['Lnormal'].item(), iteration)
        if "Llaplacian" in loss_dict:
            logger.add_scalar('train_loss_patches/laplacian_loss', loss_dict['Llaplacian'], iteration)

    psnr_test_iter = 0.0
    avg_psnr = 0.0
    # Report test and samples of training set
    if local_iteration in testing_iterations:
    # if iteration == 10:
        validation_configs = ({'name': 'train',
                               'cameras': [train_dataset[idx % len(train_dataset)] for idx in range(5, 30, 5)]},
                              {'name': 'test',
                               'cameras': [test_dataset[idx] for idx in range(len(test_dataset))]})

        psnr_train_eval = 0.0
        for config in validation_configs:
            if config['cameras'] and len(config['cameras']) > 0:
                l1_test = 0.0
                psnr_test = 0.0
                ssim_test = 0.0
                mr_l1_test = 0.0
                mr_psnr_test = 0.0
                mr_ssim_test = 0.0
                for idx, batch_data in enumerate(config['cameras']):
                    gt_image, viewpoint, p3d_camera = batch_data
                    gt_image = gt_image.cuda()
                    viewpoint = viewpoint.cuda()
                    p3d_camera = p3d_camera.cuda()

                    # st_gs_outputs = gaussian.render_image_3d_gaussian_rasterizer(
                    #     nerf_camera=viewpoint,
                    #     p3d_camera=p3d_camera,
                    #     time_idx=None,
                    #     iteration=iteration,
                    #     verbose=False,
                    #     bg_color_channel=None,
                    #     render_canonical=render_canonical,
                    #     pred_st_color=False,
                    #     pred_position=pred_position,
                    #     render_static_only=True,
                    #     render_dynamic_only=False,
                    #     return_opacities=True
                    # )

                    st_gs_outputs = gaussian.render_static_by_2dgs_rasterizer(
                        nerf_camera=viewpoint,
                        p3d_camera=p3d_camera,
                        gsRS=renderer[0],
                        gsRasterizer=renderer[1],
                        pred_position=pred_position
                    )

                    st_gs_image = torch.clamp(st_gs_outputs["image"], 0.0, 1.0)
                    # depth = easy_cmap(render_pkg['depth'][0])
                    # alpha = torch.clamp(render_pkg['alpha'], 0.0, 1.0).repeat(3, 1, 1)

                    dy_gs_outputs = gaussian.render_image_3d_gaussian_rasterizer(
                        nerf_camera=viewpoint,
                        p3d_camera=p3d_camera,
                        time_idx=None,
                        iteration=iteration,
                        verbose=False,
                        bg_color_channel=None,
                        render_canonical=False,
                        pred_st_color=False,
                        render_static_only=False,
                        render_dynamic_only=True,
                        return_colors=True,
                        return_dynamic_gs=False
                    )
                    dy_gs_image = torch.clamp(dy_gs_outputs["image"], 0, 1)
                    image = dy_gs_outputs["image"] + (1 - dy_gs_outputs["alpha"]).repeat(3, 1, 1) * st_gs_image
                    image = torch.clamp(image, 0., 1.)

                    # hybrid renderer
                    mesh_outputs = gaussian.render_image_nvdiffrast(viewpoint, p3d_camera, pred_position=pred_position, shading=shading)
                    mesh_depth = easy_cmap(mesh_outputs['depth'][0])
                    mesh_rgb = torch.clamp(mesh_outputs["image"], 0.0, 1.0)
                    hy_pred_rgb = dy_gs_outputs["image"] + (1 - dy_gs_outputs["alpha"]).repeat(3, 1, 1) * mesh_rgb
                    # hy_pred_rgb = dy_gs_outputs["image"] + mesh_rgb
                    hy_pred_rgb = torch.clamp(hy_pred_rgb, 0.0, 1.0)

                    if logger and (idx % 10 == 0):
                        grid = [gt_image, image, hy_pred_rgb, mesh_rgb, st_gs_image, dy_gs_image]
                        # grid = [gt_image, image, hy_pred_rgb, mesh_rgb, mesh_depth, dy_gs_image]
                        grid = make_grid(grid, nrow=3)
                        if logger_type == 'wandb':
                            logger.log({config['name'] + "_view/{}_gt_vs_render".format(viewpoint.image_name): logger.Image(
                                grid.transpose(0, 1).transpose(1, 2).cpu().numpy())}, step=iteration)
                        elif logger_type == 'tb':
                            logger.add_images(config['name'] + "_view/{}_gt_vs_render".format(viewpoint.image_name), grid[None],
                                              global_step=iteration)

                    l1_test += l1_loss(image, gt_image).mean().double()
                    psnr_test += psnr(image, gt_image).mean().double()
                    ssim_test += ssim(image, gt_image).mean().double()
                    mr_l1_test += l1_loss(hy_pred_rgb, gt_image).mean().double()
                    mr_psnr_test += psnr(hy_pred_rgb, gt_image).mean().double()
                    mr_ssim_test += ssim(hy_pred_rgb, gt_image).mean().double()

                psnr_test /= len(config['cameras'])
                l1_test /= len(config['cameras'])
                ssim_test /= len(config['cameras'])
                mr_l1_test /= len(config['cameras'])
                mr_psnr_test /= len(config['cameras'])
                mr_ssim_test /= len(config['cameras'])

                CONSOLE.print(
                    f"[ITER {iteration}] Evaluating {config['name']}: PSNR {psnr_test:4f} SSIM {ssim_test:4f} mPSNR {mr_psnr_test:4f} mSSIM {mr_ssim_test:4f}")
                if logger_type == 'wandb':
                    logger.log({config['name'] + '/Eval - l1': l1_test}, step=iteration)
                    logger.log({config['name'] + '/Eval - psnr': psnr_test}, step=iteration)
                    logger.log({config['name'] + '/Eval - ssim': ssim_test}, step=iteration)
                    logger.log({config['name'] + '/Eval - mrl1': mr_l1_test}, step=iteration)
                    logger.log({config['name'] + '/Eval - mr_psnr': mr_psnr_test}, step=iteration)
                    logger.log({config['name'] + '/Eval - mr_ssim': mr_ssim_test}, step=iteration)
                elif logger_type == 'tb':
                    logger.add_scalar(config['name'] + '/Eval - l1_loss', l1_test, iteration)
                    logger.add_scalar(config['name'] + '/Eval - psnr', psnr_test, iteration)
                    logger.add_scalar(config['name'] + '/Eval - ssim', ssim_test, iteration)

                if config['name'] == 'test':
                    # psnr_test_iter = psnr_test.item()
                    psnr_test_iter = mr_psnr_test.item()
                if config['name'] == 'train':
                    # psnr_train_eval = psnr_test.item()
                    psnr_train_eval = mr_psnr_test.item()

        avg_psnr = (psnr_test_iter + psnr_train_eval) / 2.
    torch.cuda.empty_cache()
    return psnr_test_iter, avg_psnr


def sd_decouple_refined_times(args, coarse_checkpoint_path):
    # ====================Parameters====================
    opt = args.opt

    render_mesh_by_nvdiffrast = True

    # -----Log and save-----
    frame_idx = [math.ceil(opt.time_duration[0] * 30), math.ceil(opt.time_duration[1] * 30)]
    duration = frame_idx[1] - frame_idx[0]
    num_iterations = 100 * duration  # Changed
    save_milestones = [i for i in range(0, num_iterations+1, 500)]
    save_iteration = [3500]

    # ====================End of parameters====================
    # Vanilla 4DGS data
    dymodelparams = args.DyModelParams
    dyoptimizationparams = args.DyOptimizationParams
    dypipelineparams = args.DyPipelineParams

    # setting optimizer params
    dyoptimizationparams.iterations = num_iterations
    dyoptimizationparams.position_lr_max_steps = num_iterations

    # num_times = 30 * (opt.time_duration[1] - opt.time_duration[0])
    # CONSOLE.print(f"[Warning] train timestamps between {opt.time_duration[0]} to {opt.time_duration[1]}")

    # Bounding box
    if opt.bboxmin is None:
        use_custom_bbox = False
    else:
        if opt.bboxmax is None:
            raise ValueError("You need to specify both bboxmin and bboxmax.")
        use_custom_bbox = True

        # Parse bboxmin
        if opt.bboxmin[0] == '(':
            opt.bboxmin = opt.bboxmin[1:]
        if opt.bboxmin[-1] == ')':
            opt.bboxmin = opt.bboxmin[:-1]
        opt.bboxmin = tuple([float(x) for x in opt.bboxmin.split(",")])

        # Parse bboxmax
        if opt.bboxmax[0] == '(':
            opt.bboxmax = opt.bboxmax[1:]
        if opt.bboxmax[-1] == ')':
            opt.bboxmax = opt.bboxmax[:-1]
        opt.bboxmax = tuple([float(x) for x in opt.bboxmax.split(",")])

    if use_custom_bbox:
        fg_bbox_min = opt.bboxmin
        fg_bbox_max = opt.bboxmax

    n_vertices_in_fg = 300_000

    # surface_mesh_to_bind_full_path = os.path.join(coarse_checkpoint_path, args.ff_mesh_name)
    surface_mesh_to_bind_full_path = os.path.join(coarse_checkpoint_path, 'level03_decim300000_depth10.ply')
    assert os.path.exists(surface_mesh_to_bind_full_path), "ply file not found!"
    CONSOLE.print(f'Loading mesh to bind to: {surface_mesh_to_bind_full_path}...')
    o3d_mesh = o3d.io.read_triangle_mesh(surface_mesh_to_bind_full_path)

    # output dir
    frame_idx = [math.ceil(opt.time_duration[0] * 30), math.ceil(opt.time_duration[1] * 30)]
    dir_name = f"frame_{frame_idx[0]}_to_{frame_idx[1]}"

    sugar_checkpoint_path = create_dir(os.path.join(opt.output_dir, 'sd_gs_mesh', opt.model_path.split("/")[-1], dir_name),
                                       coarse_checkpoint_path.split("/")[-1])
    os.makedirs(sugar_checkpoint_path, exist_ok=True)

    CONSOLE.print("-----Parsed parameters-----")
    CONSOLE.print("Source path:", opt.source_path)
    # CONSOLE.print("   > Content:", len(os.listdir(source_path)))
    CONSOLE.print("Gaussian Splatting checkpoint path:", opt.model_path)
    # CONSOLE.print("   > Content:", len(os.listdir(gs_checkpoint_path)))
    CONSOLE.print("SUGAR checkpoint path:", sugar_checkpoint_path)
    CONSOLE.print("Surface mesh to bind to:", surface_mesh_to_bind_full_path)
    CONSOLE.print("Number of vertices in the foreground:", n_vertices_in_fg)
    if use_custom_bbox:
        CONSOLE.print("Foreground bounding box min:", fg_bbox_min)
        CONSOLE.print("Foreground bounding box max:", fg_bbox_max)
    CONSOLE.print("----------------------------")

    # ====================Load NeRF model and training data====================
    # Load dataset
    CONSOLE.print(f"Loading config {opt.model_path}...")
    nerfmodel = FourDSHGaussianSplattingWrapper(
        source_path=opt.source_path,
        output_path=opt.model_path,
        pipeline=opt.rdpip,
        model_params=dymodelparams,
        pipeline_params=dypipelineparams,
        opt_params=dyoptimizationparams,
        time_ordered=False,  # loading all images in timestamp-by-timestamp
        duration=opt.time_duration,
        rot_4d=opt.rot_4d,
        force_sh_3d=opt.force_sh_3d,
        num_pts=opt.num_pts,
        num_pts_ratio=opt.num_pts_ratio,
    )

    CONSOLE.print(f'{len(nerfmodel.train_cam_dataset)} training images detected.')

    CONSOLE.print(f'Camera resolution scaled to '
                  f'{nerfmodel.image_height} x {nerfmodel.image_width}'
                  )

    # ====================Initialize SuGaR model====================
    aabb = None
    if opt.resume:
        stage2_path = os.path.join(opt.output_dir, 'sd_gs_mesh', opt.model_path.split("/")[-1], dir_name, opt.refined_mesh_name)
        ckpt_path = os.path.join(stage2_path, 'iteration_3500.pt')
        assert os.path.exists(ckpt_path), f"the ckpt of ff model not found in {ckpt_path}"
        checkpoint = torch.load(ckpt_path, map_location='cuda')
        pre_iteration = checkpoint['iteration']
        CONSOLE.print(f'Resuming from iteration {pre_iteration}')
        optimizer_state = checkpoint['optimizer_state_dict']
        if 'aabb' in checkpoint.keys():
            aabb = checkpoint['aabb']
        state_dict = checkpoint['state_dict']
        dy_points = state_dict['_dy_points'].float().cuda()
        dy_colors = SH2RGB(state_dict['_dy_features_dc'].squeeze(dim=1)).float()
    else:
        CONSOLE.print('Loading ckpt from stage1')
        ff_rest_refined_ckpt = os.path.join(coarse_checkpoint_path, 'best_avg.pt')
        assert os.path.exists(ff_rest_refined_ckpt), f"the ckpt of ff model not found in {ff_rest_refined_ckpt}"
        checkpoint = torch.load(ff_rest_refined_ckpt, map_location='cuda')
        state_dict = checkpoint['state_dict']
        if 'aabb' in checkpoint.keys():
            aabb = checkpoint['aabb']
        dy_points = state_dict['_dy_points'].float().cuda()
        dy_colors = SH2RGB(state_dict['_dy_features_dc'].squeeze(dim=1)).float()

    opt.rgbfunction = opt.rgbfunction + '+hsg+deformation3'  # kplane, nerf2mesh

    sugar = SD_polymlp(
        nerfmodel=nerfmodel,
        rgbfunction=opt.rgbfunction,
        pipeline=opt.rdpip,
        points=torch.zeros(1),
        colors=torch.zeros(1),
        times=None,
        time_duration=opt.time_duration,
        deformation_method=opt.deformation_method,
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

    if not opt.resume:
        state_dict.pop('_points')
        state_dict.pop('all_densities')
        state_dict.pop('_scales')
        state_dict.pop('_quaternions')
        state_dict.pop('_features_dc')
        state_dict.pop('_features_rest')

        new_state_dict = OrderedDict()
        for k, v in state_dict.items():
            if 'pos_pred' in k:
                new_k = k.replace('pos_pred', 'dy_gs_predictor')
            else:
                new_k = k
            new_state_dict[new_k] = v

        load_result = sugar.load_state_dict(new_state_dict, strict=False)
    else:
        load_result = sugar.load_state_dict(state_dict, strict=True)
    if load_result.unexpected_keys:
        raise RuntimeError(f"Unexpected keys found: {load_result.unexpected_keys}")
    if load_result.missing_keys:
        CONSOLE.print(f"Missing keys ignored: {load_result.missing_keys}")

    if aabb is None:
        xyz_max = nerfmodel.pcd.points.max(axis=0)
        xyz_min = nerfmodel.pcd.points.min(axis=0)
    else:
        xyz_max = aabb[0]
        xyz_min = aabb[1]
    sugar.dy_gs_predictor.deformation.deformation_net.set_aabb(xyz_max, xyz_min)
    sxyz_max, sxyz_min = None, None
    if hasattr(sugar.color_field, 'hex_encoder'):
        sxyz_max = sugar._points.max(axis=0).values
        sxyz_max = sxyz_max.detach().cpu().numpy()
        sxyz_min = sugar._points.min(axis=0).values
        sxyz_min = sxyz_min.detach().cpu().numpy()
        sugar.color_field.hex_encoder.encoder.set_aabb(sxyz_max, sxyz_min)

    CONSOLE.print(f'SuGaR model has been initialized.')

    torch.cuda.empty_cache()

    # Compute scene extent
    cameras_spatial_extent = sugar.get_cameras_spatial_extent()

    # ====================Initialize optimizer====================
    if use_custom_bbox:
        bbox_radius = ((torch.tensor(fg_bbox_max) - torch.tensor(fg_bbox_min)).norm(dim=-1) / 2.).item()
    else:
        bbox_radius = cameras_spatial_extent
    spatial_lr_scale = 10. * bbox_radius / torch.tensor(n_vertices_in_fg).pow(1 / 2).item()
    print("Using as spatial_lr_scale:", spatial_lr_scale, "with bbox_radius:", bbox_radius, "and n_vertices_in_fg:", n_vertices_in_fg)

    opt_params = OptimizationParams(dyoptimizationparams)
    optimizer = Refined_PNDGaussianOptimizer(sugar, opt_params, spatial_lr_scale=spatial_lr_scale)
    if opt.resume:
        optimizer.load_state_dict(optimizer_state)

    # ====================Initialize densifier====================

    densification_interval = dyoptimizationparams.densification_interval  # 100
    densify_grad_threshold = dyoptimizationparams.densify_grad_threshold  # 0.0002
    prune_opacity_threshold = dyoptimizationparams.thresh_opa_prune  # 0.005

    gaussian_densifier = SD_Stage2Densifier(
        sugar_model=sugar,
        sugar_optimizer=optimizer,
        grad_threshold=0.0002,
        min_opacity=0.1,
        max_screen_size=20,
        scene_extent=cameras_spatial_extent,
        percent_dense=dyoptimizationparams.percent_dense,
    )
    CONSOLE.print("Dynamic Gaussian Densifier initialized.")

    # ====================Create dataloader====================
    training_dataset = nerfmodel.train_cam_dataset
    testing_dataset = nerfmodel.test_cam_dataset
    training_dataloader = DataLoader(training_dataset, batch_size=2, shuffle=True, num_workers=4,
                                     collate_fn=lambda x: x, pin_memory=True, drop_last=True)

    # ====================Start training====================
    # logger setup
    if opt.logger == 'wandb':
        import wandb
        wandb.login(key='local-21b7f10d89bb23699116769991b0535bb043afe5', host='http://192.168.1.172:8080')
        wandb.init(project="refine-sd-mesh-gs", name=f'{opt.model_path.split("/")[-1]}')
        logger = wandb
    elif opt.logger == 'tb':
        from torch.utils.tensorboard import SummaryWriter
        logger = SummaryWriter(sugar_checkpoint_path)
        CONSOLE.print("Using Tensorboard as logger")
    else:
        CONSOLE.print("Logger not available: not logging progress")
        logger = None

    _, gsRS, gsRasterizer = getrenderpip('train_original_2dgs')  # train_ours_hybrid

    sugar.train()
    sugar.color_field.train()

    num_iterations = 8000
    progress = Progress(
        console=CONSOLE
    )
    progress_task = progress.add_task(description="Refining", total=num_iterations)
    progress.start()

    best_psnr, best_avg_psnr = 0, 0
    iteration = 0
    dynamic_start = 501
    mesh_start = dynamic_start + 3000
    densify_until_iter = mesh_start
    co_start = mesh_start + 1000
    shading = 'full'
    if opt.resume:
        iteration = pre_iteration
    pred_position = False
    for epoch in range(999_999):
        if iteration >= num_iterations:
            sys.exit(0)

        # batch training
        for data in training_dataloader:
            iteration += 1

            # Update learning rates
            optimizer.update_learning_rate(iteration)

            batch_dy_point_grad, batch_dy_visibility_filter, batch_dy_radii = [], [], []
            # We iterate per image in batch
            for i in range(opt.batch_size):
                gt_image, gs_camera, p3d_camera = data[i]
                gt_image = gt_image.cuda()  # [3, w, h]
                gs_camera = gs_camera.cuda()
                p3d_camera = p3d_camera.cuda()

                mr_L1, mr_Lssim = 0., 0.
                # st_gs_outputs = sugar.render_image_3d_gaussian_rasterizer(
                #     nerf_camera=gs_camera,
                #     p3d_camera=p3d_camera,
                #     time_idx=None,
                #     iteration=iteration,
                #     verbose=False,
                #     bg_color_channel=None,
                #     render_canonical=False,
                #     pred_st_color=False,
                #     pred_position=pred_position,
                #     render_static_only=True,
                #     render_dynamic_only=False,
                #     return_2d_radii=True,
                #     return_dynamic_gs=False
                # )

                st_gs_outputs = sugar.render_static_by_2dgs_rasterizer(
                        nerf_camera=gs_camera,
                        p3d_camera=p3d_camera,
                        gsRS=gsRS,
                        gsRasterizer=gsRasterizer,
                        bg_color_channel=None,
                        pred_position=True,
                        return_2d_radii=True,
                    )

                if iteration <= dynamic_start:
                    L1 = l1_loss(st_gs_outputs["image"], gt_image)
                    Lssim = 1.0 - ssim(st_gs_outputs["image"], gt_image)
                    loss = (1.0 - dyoptimizationparams.lambda_dssim) * L1 + dyoptimizationparams.lambda_dssim * Lssim

                elif iteration > dynamic_start:
                    dy_gs_outputs = sugar.render_image_3d_gaussian_rasterizer(
                        nerf_camera=gs_camera,
                        p3d_camera=p3d_camera,
                        time_idx=None,
                        iteration=iteration,
                        verbose=False,
                        bg_color_channel=None,
                        render_canonical=False,
                        pred_st_color=False,
                        render_static_only=False,
                        render_dynamic_only=True,
                        return_dynamic_gs=True,
                        return_2d_radii=True
                    )
                    st_rgb = (1 - dy_gs_outputs["alpha"]) * st_gs_outputs["image"]
                    pred_rgb = dy_gs_outputs["image"] + st_rgb
                    pred_rgb = torch.clamp(pred_rgb, 0., 1.)
                    L1 = l1_loss(pred_rgb, gt_image)
                    Lssim = 1.0 - ssim(pred_rgb, gt_image)
                    loss = (1.0 - dyoptimizationparams.lambda_dssim) * L1 + dyoptimizationparams.lambda_dssim * Lssim

                    radii = dy_gs_outputs['radii']
                    visibility_filter = dy_gs_outputs['visibility_filter']
                    viewspace_points = dy_gs_outputs['viewspace_points']

                if iteration == mesh_start:
                    sugar.record_deformated_verts()
                if mesh_start < iteration < co_start:
                    mesh_outputs = sugar.render_image_nvdiffrast(gs_camera, p3d_camera, pred_position=pred_position, shading='full')
                    # 直接用真值，性能很差
                    # hy_pred_rgb = dy_gs_outputs["image"] + (1 - dy_gs_outputs["alpha"]) * mesh_outputs["image"]
                    # mr_L1 = l1_loss(hy_pred_rgb, gt_image)
                    # mr_Lssim = 1.0 - ssim(hy_pred_rgb, gt_image)

                    # 只用l1损失蒸馏不会梯度下降
                    # 出现很奇怪的颜色，过拟合？
                    mr_L1 = l1_loss(mesh_outputs["image"], st_gs_outputs["image"].detach())
                    mr_Lssim = 1.0 - ssim(mesh_outputs["image"], st_gs_outputs["image"].detach())
                    # mr_L1 = l1_loss(mesh_outputs["image"], st_rgb.detach())
                    # mr_Lssim = 1.0 - ssim(mesh_outputs["image"], st_rgb.detach())
                    loss = loss + (1.0 - dyoptimizationparams.lambda_dssim) * mr_L1 + dyoptimizationparams.lambda_dssim * mr_Lssim
                elif iteration >= co_start:
                # if iteration > mesh_start:
                    # join train albedo and specular
                    mesh_outputs = sugar.render_image_nvdiffrast(gs_camera, p3d_camera, pred_position=pred_position, shading='full')
                    hy_pred_rgb = dy_gs_outputs["image"] + (1 - dy_gs_outputs["alpha"]) * mesh_outputs["image"]
                    # hy_pred_rgb = dy_gs_outputs["image"] + mesh_outputs["image"]
                    hy_pred_rgb = torch.clamp(hy_pred_rgb, 0., 1.)
                    mr_L1 = l1_loss(hy_pred_rgb, gt_image)
                    mr_Lssim = 1.0 - ssim(hy_pred_rgb, gt_image)
                    loss = loss + (1.0 - dyoptimizationparams.lambda_dssim) * mr_L1 + dyoptimizationparams.lambda_dssim * mr_Lssim

                # loss dict used for logger
                losses = {'L1': L1.item(), 'Lssim': Lssim.item(), 'mr_L1': mr_L1, 'mr_Lssim': mr_Lssim}

                if iteration > mesh_start:
                    if 'specular' in mesh_outputs.keys():
                        # specular_mask = mesh_outputs['specular'] > 0.5
                        # if specular_mask.sum() > 0:
                        #     loss = loss + 0.1 * (mesh_outputs['specular'][specular_mask] - 0.5).mean()
                        Lspecular = 1e-5 * (mesh_outputs['specular'] ** 2).sum(-1).mean()
                        losses['Lspecular'] = Lspecular
                        loss = loss + Lspecular

                if iteration > dynamic_start:
                    # dynamic loss
                    mask = gs_camera.dynamic_mask
                    mask = mask.unsqueeze(0).repeat(3, 1, 1)
                    if iteration < co_start:
                        dyL1 = l1_loss_mask(pred_rgb * mask, gt_image * mask, mask)
                    else:
                        dyL1 = l1_loss_mask(hy_pred_rgb * mask, gt_image * mask, mask)
                    losses['dyL1'] = dyL1
                    loss = loss + dyL1

                    # hex tv loss
                    tv_loss = sugar.dy_gs_predictor.deformation.compute_regulation(plane_tv_weight=0.0002,
                                                                                   time_smoothness_weight=0.001,
                                                                                   l1_time_planes_weight=0.0001)
                    losses['Ltv'] = tv_loss
                    loss = loss + tv_loss

                    st_tv_loss = sugar.color_field.hex_encoder.compute_regulation(plane_tv_weight=0.0002,
                                                                                  time_smoothness_weight=0.001,
                                                                                  l1_time_planes_weight=0.0001)
                    losses['Lsttv'] = st_tv_loss
                    loss = loss + st_tv_loss

                    # size_mask = dy_gs_outputs['dy_scales'].max(dim=1).values > 0.12 * cameras_spatial_extent
                    # if size_mask.sum() > 0:
                    #     dy_scale = 0.1 * (dy_gs_outputs['dy_scales'][size_mask].max(dim=1).values - 0.12 * cameras_spatial_extent).mean()
                    #     losses['Lscale'] = dy_scale
                    #     loss = loss + dy_scale

                # surface loss
                use_surface_mesh_normal_consistency_loss = True
                surface_mesh = sugar.deformed_surface_mesh(pred_position=pred_position)
                if use_surface_mesh_normal_consistency_loss:
                    Lnormal = 0.1 * mesh_normal_consistency(surface_mesh)
                    loss = loss + Lnormal
                    losses['Lnormal'] = Lnormal

                # Update parameters
                loss = loss / opt.batch_size
                loss.backward()
                losses['loss'] = loss.item()

                # batch dict used for densification
                if iteration > dynamic_start and opt.batch_size > 1:
                    dy_points_grad = viewspace_points.grad
                    batch_dy_point_grad.append(torch.norm(dy_points_grad[:, :2], dim=-1))
                    batch_dy_radii.append(radii)
                    batch_dy_visibility_filter.append(visibility_filter)

            if iteration > dynamic_start and opt.batch_size > 1:
                dy_visibility_count = torch.stack(batch_dy_visibility_filter, 1).sum(1)
                dy_visibility_filter = dy_visibility_count > 0

                dy_radii = torch.stack(batch_dy_radii, 1).max(1)[0]

                batch_viewspace_dy_point_grad = torch.stack(batch_dy_point_grad, 1).sum(1)
                batch_viewspace_dy_point_grad[dy_visibility_filter] = batch_viewspace_dy_point_grad[dy_visibility_filter] * opt.batch_size / dy_visibility_count[dy_visibility_filter]
                batch_viewspace_dy_point_grad = batch_viewspace_dy_point_grad.unsqueeze(1)

            with torch.no_grad():
                # logger
                test_psnr, avg_psnr = logger_eval(args.logger, logger, iteration, losses, save_milestones,
                                                  training_dataset, testing_dataset, sugar, [gsRS, gsRasterizer],
                                                  render_canonical=False, pred_st_color=False, pred_position=pred_position, shading=shading)

                # Print loss
                progress.update(progress_task, advance=1,
                                description=f"I={iteration}, l1: {L1.item():4f}, Lssim: {Lssim.item():4f}, mr_L1: {mr_L1:4f}, mr_Lssim: {mr_Lssim:4f}")

                # Save model
                if iteration > 0 and iteration in save_milestones:
                    if test_psnr >= best_psnr:
                        best_psnr = test_psnr
                        CONSOLE.print("[ITER {}] Saving best checkpoint".format(iteration))
                        model_path = os.path.join(sugar_checkpoint_path, f'best.pt')
                        sugar.save_model(path=model_path, iteration=iteration, aabb=[xyz_max, xyz_min], saabb=[sxyz_max, sxyz_min])
                        # torch.save((sugar.capture_added_gs()), model_path)
                if iteration in save_iteration:
                    model_path = os.path.join(sugar_checkpoint_path, f'iteration_{iteration}.pt')
                    sugar.save_model(path=model_path, iteration=iteration, aabb=[xyz_max, xyz_min], saabb=[sxyz_max, sxyz_min], optimizer_state_dict=optimizer.state_dict())

                # only allow dynamic gaussians increase
                if dynamic_start < iteration < densify_until_iter:
                    if opt.batch_size == 1:
                        gaussian_densifier.update_dy_densification_stats(viewspace_points, radii, visibility_filter)
                    else:
                        gaussian_densifier.dy_max_radii2D[dy_visibility_filter] = torch.max(gaussian_densifier.dy_max_radii2D[dy_visibility_filter],
                                                                                            dy_radii[dy_visibility_filter])
                        gaussian_densifier.update_dy_densification_stats_grad(batch_viewspace_dy_point_grad, dy_visibility_filter)

                        if iteration % densification_interval == 0:
                            # dy_num_thre = 100_000 if iteration < (dynamic_start + 500) else 150_000
                            dy_num_thre = 150_000  # 65_000
                            gaussian_densifier.densify_and_prune(dy_num_thre, densify_grad_threshold, prune_opacity_threshold,
                                                                 cameras_spatial_extent)

                            gaussian_densifier.progressive_decrease_dy_opacity()

                # Optimization step
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)


def sd_decouple_refined_times_100K(args, coarse_checkpoint_path):
    # ====================Parameters====================
    opt = args.opt

    render_mesh_by_nvdiffrast = True

    # -----Log and save-----
    frame_idx = [math.ceil(opt.time_duration[0] * 30), math.ceil(opt.time_duration[1] * 30)]
    duration = frame_idx[1] - frame_idx[0]
    num_iterations = 100 * duration  # Changed
    save_milestones = [i for i in range(0, num_iterations+1, 500)]
    save_iteration = [3500]

    # ====================End of parameters====================
    # Vanilla 4DGS data
    dymodelparams = args.DyModelParams
    dyoptimizationparams = args.DyOptimizationParams
    dypipelineparams = args.DyPipelineParams

    # setting optimizer params
    dyoptimizationparams.iterations = num_iterations
    dyoptimizationparams.position_lr_max_steps = num_iterations

    # num_times = 30 * (opt.time_duration[1] - opt.time_duration[0])
    # CONSOLE.print(f"[Warning] train timestamps between {opt.time_duration[0]} to {opt.time_duration[1]}")

    # Bounding box
    if opt.bboxmin is None:
        use_custom_bbox = False
    else:
        if opt.bboxmax is None:
            raise ValueError("You need to specify both bboxmin and bboxmax.")
        use_custom_bbox = True

        # Parse bboxmin
        if opt.bboxmin[0] == '(':
            opt.bboxmin = opt.bboxmin[1:]
        if opt.bboxmin[-1] == ')':
            opt.bboxmin = opt.bboxmin[:-1]
        opt.bboxmin = tuple([float(x) for x in opt.bboxmin.split(",")])

        # Parse bboxmax
        if opt.bboxmax[0] == '(':
            opt.bboxmax = opt.bboxmax[1:]
        if opt.bboxmax[-1] == ')':
            opt.bboxmax = opt.bboxmax[:-1]
        opt.bboxmax = tuple([float(x) for x in opt.bboxmax.split(",")])

    if use_custom_bbox:
        fg_bbox_min = opt.bboxmin
        fg_bbox_max = opt.bboxmax

    n_vertices_in_fg = 300_000

    # surface_mesh_to_bind_full_path = os.path.join(coarse_checkpoint_path, args.ff_mesh_name)
    surface_mesh_to_bind_full_path = os.path.join(coarse_checkpoint_path, 'level03_decim1000000_depth10.ply')
    assert os.path.exists(surface_mesh_to_bind_full_path), "ply file not found!"
    CONSOLE.print(f'Loading mesh to bind to: {surface_mesh_to_bind_full_path}...')
    o3d_mesh = o3d.io.read_triangle_mesh(surface_mesh_to_bind_full_path)

    # output dir
    frame_idx = [math.ceil(opt.time_duration[0] * 30), math.ceil(opt.time_duration[1] * 30)]
    dir_name = f"frame_{frame_idx[0]}_to_{frame_idx[1]}"

    sugar_checkpoint_path = os.path.join(opt.output_dir, 'sd_gs_mesh', opt.model_path.split("/")[-1], dir_name, f'{coarse_checkpoint_path.split("/")[-1]}_100K')

    os.makedirs(sugar_checkpoint_path, exist_ok=True)

    CONSOLE.print("-----Parsed parameters-----")
    CONSOLE.print("Source path:", opt.source_path)
    # CONSOLE.print("   > Content:", len(os.listdir(source_path)))
    CONSOLE.print("Gaussian Splatting checkpoint path:", opt.model_path)
    # CONSOLE.print("   > Content:", len(os.listdir(gs_checkpoint_path)))
    CONSOLE.print("SUGAR checkpoint path:", sugar_checkpoint_path)
    CONSOLE.print("Surface mesh to bind to:", surface_mesh_to_bind_full_path)
    CONSOLE.print("Number of vertices in the foreground:", n_vertices_in_fg)
    if use_custom_bbox:
        CONSOLE.print("Foreground bounding box min:", fg_bbox_min)
        CONSOLE.print("Foreground bounding box max:", fg_bbox_max)
    CONSOLE.print("----------------------------")

    # ====================Load NeRF model and training data====================
    # Load dataset
    CONSOLE.print(f"Loading config {opt.model_path}...")
    nerfmodel = FourDSHGaussianSplattingWrapper(
        source_path=opt.source_path,
        output_path=opt.model_path,
        pipeline=opt.rdpip,
        model_params=dymodelparams,
        pipeline_params=dypipelineparams,
        opt_params=dyoptimizationparams,
        time_ordered=False,  # loading all images in timestamp-by-timestamp
        duration=opt.time_duration,
        rot_4d=opt.rot_4d,
        force_sh_3d=opt.force_sh_3d,
        num_pts=opt.num_pts,
        num_pts_ratio=opt.num_pts_ratio,
    )

    CONSOLE.print(f'{len(nerfmodel.train_cam_dataset)} training images detected.')

    CONSOLE.print(f'Camera resolution scaled to '
                  f'{nerfmodel.image_height} x {nerfmodel.image_width}'
                  )

    # ====================Initialize SuGaR model====================
    aabb = None
    if opt.resume:
        stage2_path = os.path.join(opt.output_dir, 'sd_gs_mesh', opt.model_path.split("/")[-1], dir_name, opt.refined_mesh_name)
        ckpt_path = os.path.join(stage2_path, 'iteration_3500.pt')
        assert os.path.exists(ckpt_path), f"the ckpt of ff model not found in {ckpt_path}"
        checkpoint = torch.load(ckpt_path, map_location='cuda')
        pre_iteration = checkpoint['iteration']
        CONSOLE.print(f'Resuming from iteration {pre_iteration}')
        optimizer_state = checkpoint['optimizer_state_dict']
        if 'aabb' in checkpoint.keys():
            aabb = checkpoint['aabb']
        state_dict = checkpoint['state_dict']
        dy_points = state_dict['_dy_points'].float().cuda()
        dy_colors = SH2RGB(state_dict['_dy_features_dc'].squeeze(dim=1)).float()
    else:
        CONSOLE.print('Loading ckpt from stage1')
        ff_rest_refined_ckpt = os.path.join(coarse_checkpoint_path, 'best_avg.pt')
        assert os.path.exists(ff_rest_refined_ckpt), f"the ckpt of ff model not found in {ff_rest_refined_ckpt}"
        checkpoint = torch.load(ff_rest_refined_ckpt, map_location='cuda')
        state_dict = checkpoint['state_dict']
        if 'aabb' in checkpoint.keys():
            aabb = checkpoint['aabb']
        dy_points = state_dict['_dy_points'].float().cuda()
        dy_colors = SH2RGB(state_dict['_dy_features_dc'].squeeze(dim=1)).float()

    opt.rgbfunction = opt.rgbfunction + '+hsg+deformation3'  # kplane, nerf2mesh

    sugar = SD_polymlp(
        nerfmodel=nerfmodel,
        rgbfunction=opt.rgbfunction,
        pipeline=opt.rdpip,
        points=torch.zeros(1),
        colors=torch.zeros(1),
        times=None,
        time_duration=opt.time_duration,
        deformation_method=opt.deformation_method,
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

    if not opt.resume:
        state_dict.pop('_points')
        state_dict.pop('all_densities')
        state_dict.pop('_scales')
        state_dict.pop('_quaternions')
        state_dict.pop('_features_dc')
        state_dict.pop('_features_rest')

        new_state_dict = OrderedDict()
        for k, v in state_dict.items():
            if 'pos_pred' in k:
                new_k = k.replace('pos_pred', 'dy_gs_predictor')
            else:
                new_k = k
            new_state_dict[new_k] = v

        load_result = sugar.load_state_dict(new_state_dict, strict=False)
    else:
        load_result = sugar.load_state_dict(state_dict, strict=True)
    if load_result.unexpected_keys:
        raise RuntimeError(f"Unexpected keys found: {load_result.unexpected_keys}")
    if load_result.missing_keys:
        CONSOLE.print(f"Missing keys ignored: {load_result.missing_keys}")

    if aabb is None:
        xyz_max = nerfmodel.pcd.points.max(axis=0)
        xyz_min = nerfmodel.pcd.points.min(axis=0)
    else:
        xyz_max = aabb[0]
        xyz_min = aabb[1]
    sugar.dy_gs_predictor.deformation.deformation_net.set_aabb(xyz_max, xyz_min)
    sxyz_max, sxyz_min = None, None
    if hasattr(sugar.color_field, 'hex_encoder'):
        sxyz_max = sugar._points.max(axis=0).values
        sxyz_max = sxyz_max.detach().cpu().numpy()
        sxyz_min = sugar._points.min(axis=0).values
        sxyz_min = sxyz_min.detach().cpu().numpy()
        sugar.color_field.hex_encoder.encoder.set_aabb(sxyz_max, sxyz_min)

    CONSOLE.print(f'SuGaR model has been initialized.')

    torch.cuda.empty_cache()

    # Compute scene extent
    cameras_spatial_extent = sugar.get_cameras_spatial_extent()

    # ====================Initialize optimizer====================
    if use_custom_bbox:
        bbox_radius = ((torch.tensor(fg_bbox_max) - torch.tensor(fg_bbox_min)).norm(dim=-1) / 2.).item()
    else:
        bbox_radius = cameras_spatial_extent
    spatial_lr_scale = 10. * bbox_radius / torch.tensor(n_vertices_in_fg).pow(1 / 2).item()
    print("Using as spatial_lr_scale:", spatial_lr_scale, "with bbox_radius:", bbox_radius, "and n_vertices_in_fg:", n_vertices_in_fg)

    opt_params = OptimizationParams(dyoptimizationparams)
    optimizer = Refined_PNDGaussianOptimizer(sugar, opt_params, spatial_lr_scale=spatial_lr_scale)
    if opt.resume:
        optimizer.load_state_dict(optimizer_state)

    # ====================Initialize densifier====================

    densification_interval = dyoptimizationparams.densification_interval  # 100
    densify_grad_threshold = dyoptimizationparams.densify_grad_threshold  # 0.0002
    prune_opacity_threshold = dyoptimizationparams.thresh_opa_prune  # 0.005

    gaussian_densifier = SD_Stage2Densifier(
        sugar_model=sugar,
        sugar_optimizer=optimizer,
        grad_threshold=0.0002,
        min_opacity=0.1,
        max_screen_size=20,
        scene_extent=cameras_spatial_extent,
        percent_dense=dyoptimizationparams.percent_dense,
    )
    CONSOLE.print("Dynamic Gaussian Densifier initialized.")

    # ====================Create dataloader====================
    training_dataset = nerfmodel.train_cam_dataset
    testing_dataset = nerfmodel.test_cam_dataset
    training_dataloader = DataLoader(training_dataset, batch_size=2, shuffle=True, num_workers=4,
                                     collate_fn=lambda x: x, pin_memory=True, drop_last=True)

    # ====================Start training====================
    # logger setup
    if opt.logger == 'wandb':
        import wandb
        wandb.login(key='local-21b7f10d89bb23699116769991b0535bb043afe5', host='http://192.168.1.172:8080')
        wandb.init(project="refine-sd-mesh-gs", name=f'{opt.model_path.split("/")[-1]}_100K')
        logger = wandb
    elif opt.logger == 'tb':
        from torch.utils.tensorboard import SummaryWriter
        logger = SummaryWriter(sugar_checkpoint_path)
        CONSOLE.print("Using Tensorboard as logger")
    else:
        CONSOLE.print("Logger not available: not logging progress")
        logger = None

    _, gsRS, gsRasterizer = getrenderpip('train_original_2dgs')  # train_ours_hybrid

    sugar.train()
    sugar.color_field.train()

    num_iterations = 8000
    progress = Progress(
        console=CONSOLE
    )
    progress_task = progress.add_task(description="Refining", total=num_iterations)
    progress.start()

    best_psnr, best_avg_psnr = 0, 0
    iteration = 0
    dynamic_start = 501
    mesh_start = dynamic_start + 3000
    densify_until_iter = mesh_start
    co_start = mesh_start + 1000
    shading = 'full'
    if opt.resume:
        iteration = pre_iteration
    pred_position = False
    for epoch in range(999_999):
        if iteration >= num_iterations:
            sys.exit(0)

        # batch training
        for data in training_dataloader:
            iteration += 1

            # Update learning rates
            optimizer.update_learning_rate(iteration)

            batch_dy_point_grad, batch_dy_visibility_filter, batch_dy_radii = [], [], []
            # We iterate per image in batch
            for i in range(opt.batch_size):
                gt_image, gs_camera, p3d_camera = data[i]
                gt_image = gt_image.cuda()  # [3, w, h]
                gs_camera = gs_camera.cuda()
                p3d_camera = p3d_camera.cuda()

                mr_L1, mr_Lssim = 0., 0.
                # st_gs_outputs = sugar.render_image_3d_gaussian_rasterizer(
                #     nerf_camera=gs_camera,
                #     p3d_camera=p3d_camera,
                #     time_idx=None,
                #     iteration=iteration,
                #     verbose=False,
                #     bg_color_channel=None,
                #     render_canonical=False,
                #     pred_st_color=False,
                #     pred_position=pred_position,
                #     render_static_only=True,
                #     render_dynamic_only=False,
                #     return_2d_radii=True,
                #     return_dynamic_gs=False
                # )
                st_gs_outputs = sugar.render_static_by_2dgs_rasterizer(
                        nerf_camera=gs_camera,
                        p3d_camera=p3d_camera,
                        gsRS=gsRS,
                        gsRasterizer=gsRasterizer,
                        bg_color_channel=None,
                        pred_position=True,
                        return_2d_radii=True,
                    )

                if iteration <= dynamic_start:
                    L1 = l1_loss(st_gs_outputs["image"], gt_image)
                    Lssim = 1.0 - ssim(st_gs_outputs["image"], gt_image)
                    loss = (1.0 - dyoptimizationparams.lambda_dssim) * L1 + dyoptimizationparams.lambda_dssim * Lssim

                elif iteration > dynamic_start:
                    dy_gs_outputs = sugar.render_image_3d_gaussian_rasterizer(
                        nerf_camera=gs_camera,
                        p3d_camera=p3d_camera,
                        time_idx=None,
                        iteration=iteration,
                        verbose=False,
                        bg_color_channel=None,
                        render_canonical=False,
                        pred_st_color=False,
                        render_static_only=False,
                        render_dynamic_only=True,
                        return_dynamic_gs=True,
                        return_2d_radii=True
                    )
                    st_rgb = (1 - dy_gs_outputs["alpha"]) * st_gs_outputs["image"]
                    pred_rgb = dy_gs_outputs["image"] + st_rgb
                    pred_rgb = torch.clamp(pred_rgb, 0., 1.)
                    L1 = l1_loss(pred_rgb, gt_image)
                    Lssim = 1.0 - ssim(pred_rgb, gt_image)
                    loss = (1.0 - dyoptimizationparams.lambda_dssim) * L1 + dyoptimizationparams.lambda_dssim * Lssim

                    radii = dy_gs_outputs['radii']
                    visibility_filter = dy_gs_outputs['visibility_filter']
                    viewspace_points = dy_gs_outputs['viewspace_points']

                if iteration == mesh_start:
                    sugar.record_deformated_verts()
                if mesh_start < iteration < co_start:
                    mesh_outputs = sugar.render_image_nvdiffrast(gs_camera, p3d_camera, pred_position=pred_position, shading='full')
                    # 直接用真值，性能很差
                    # hy_pred_rgb = dy_gs_outputs["image"] + (1 - dy_gs_outputs["alpha"]) * mesh_outputs["image"]
                    # mr_L1 = l1_loss(hy_pred_rgb, gt_image)
                    # mr_Lssim = 1.0 - ssim(hy_pred_rgb, gt_image)

                    # 只用l1损失蒸馏不会梯度下降
                    # 出现很奇怪的颜色，过拟合？
                    mr_L1 = l1_loss(mesh_outputs["image"], st_gs_outputs["image"].detach())
                    mr_Lssim = 1.0 - ssim(mesh_outputs["image"], st_gs_outputs["image"].detach())
                    # mr_L1 = l1_loss(mesh_outputs["image"], st_rgb.detach())
                    # mr_Lssim = 1.0 - ssim(mesh_outputs["image"], st_rgb.detach())
                    loss = loss + (1.0 - dyoptimizationparams.lambda_dssim) * mr_L1 + dyoptimizationparams.lambda_dssim * mr_Lssim
                elif iteration >= co_start:
                # if iteration > mesh_start:
                    # join train albedo and specular
                    mesh_outputs = sugar.render_image_nvdiffrast(gs_camera, p3d_camera, pred_position=pred_position, shading='full')
                    hy_pred_rgb = dy_gs_outputs["image"] + (1 - dy_gs_outputs["alpha"]) * mesh_outputs["image"]
                    # hy_pred_rgb = dy_gs_outputs["image"] + mesh_outputs["image"]
                    hy_pred_rgb = torch.clamp(hy_pred_rgb, 0., 1.)
                    mr_L1 = l1_loss(hy_pred_rgb, gt_image)
                    mr_Lssim = 1.0 - ssim(hy_pred_rgb, gt_image)
                    loss = loss + (1.0 - dyoptimizationparams.lambda_dssim) * mr_L1 + dyoptimizationparams.lambda_dssim * mr_Lssim

                # loss dict used for logger
                losses = {'L1': L1.item(), 'Lssim': Lssim.item(), 'mr_L1': mr_L1, 'mr_Lssim': mr_Lssim}

                if iteration > mesh_start:
                    if 'specular' in mesh_outputs.keys():
                        # specular_mask = mesh_outputs['specular'] > 0.5
                        # if specular_mask.sum() > 0:
                        #     loss = loss + 0.1 * (mesh_outputs['specular'][specular_mask] - 0.5).mean()
                        Lspecular = 1e-5 * (mesh_outputs['specular'] ** 2).sum(-1).mean()
                        losses['Lspecular'] = Lspecular
                        loss = loss + Lspecular

                if iteration > dynamic_start:
                    # dynamic loss
                    mask = gs_camera.dynamic_mask
                    mask = mask.unsqueeze(0).repeat(3, 1, 1)
                    if iteration < co_start:
                        dyL1 = l1_loss_mask(pred_rgb * mask, gt_image * mask, mask)
                    else:
                        dyL1 = l1_loss_mask(hy_pred_rgb * mask, gt_image * mask, mask)
                    losses['dyL1'] = dyL1
                    loss = loss + dyL1

                    # hex tv loss
                    tv_loss = sugar.dy_gs_predictor.deformation.compute_regulation(plane_tv_weight=0.0002,
                                                                                   time_smoothness_weight=0.001,
                                                                                   l1_time_planes_weight=0.0001)
                    losses['Ltv'] = tv_loss
                    loss = loss + tv_loss

                    st_tv_loss = sugar.color_field.hex_encoder.compute_regulation(plane_tv_weight=0.0002,
                                                                                  time_smoothness_weight=0.001,
                                                                                  l1_time_planes_weight=0.0001)
                    losses['Lsttv'] = st_tv_loss
                    loss = loss + st_tv_loss

                    # size_mask = dy_gs_outputs['dy_scales'].max(dim=1).values > 0.12 * cameras_spatial_extent
                    # if size_mask.sum() > 0:
                    #     dy_scale = 0.1 * (dy_gs_outputs['dy_scales'][size_mask].max(dim=1).values - 0.12 * cameras_spatial_extent).mean()
                    #     losses['Lscale'] = dy_scale
                    #     loss = loss + dy_scale

                # surface loss
                use_surface_mesh_normal_consistency_loss = True
                surface_mesh = sugar.deformed_surface_mesh(pred_position=pred_position)
                if use_surface_mesh_normal_consistency_loss:
                    Lnormal = 0.1 * mesh_normal_consistency(surface_mesh)
                    loss = loss + Lnormal
                    losses['Lnormal'] = Lnormal

                # Update parameters
                loss = loss / opt.batch_size
                loss.backward()
                losses['loss'] = loss.item()

                # batch dict used for densification
                if iteration > dynamic_start and opt.batch_size > 1:
                    dy_points_grad = viewspace_points.grad
                    batch_dy_point_grad.append(torch.norm(dy_points_grad[:, :2], dim=-1))
                    batch_dy_radii.append(radii)
                    batch_dy_visibility_filter.append(visibility_filter)

            if iteration > dynamic_start and opt.batch_size > 1:
                dy_visibility_count = torch.stack(batch_dy_visibility_filter, 1).sum(1)
                dy_visibility_filter = dy_visibility_count > 0

                dy_radii = torch.stack(batch_dy_radii, 1).max(1)[0]

                batch_viewspace_dy_point_grad = torch.stack(batch_dy_point_grad, 1).sum(1)
                batch_viewspace_dy_point_grad[dy_visibility_filter] = batch_viewspace_dy_point_grad[dy_visibility_filter] * opt.batch_size / dy_visibility_count[dy_visibility_filter]
                batch_viewspace_dy_point_grad = batch_viewspace_dy_point_grad.unsqueeze(1)

            with torch.no_grad():
                # logger
                test_psnr, avg_psnr = logger_eval(args.logger, logger, iteration, losses, save_milestones,
                                                  training_dataset, testing_dataset, sugar, [gsRS, gsRasterizer],
                                                  render_canonical=False, pred_st_color=False, pred_position=pred_position, shading=shading)

                # Print loss
                progress.update(progress_task, advance=1,
                                description=f"I={iteration}, l1: {L1.item():4f}, Lssim: {Lssim.item():4f}, mr_L1: {mr_L1:4f}, mr_Lssim: {mr_Lssim:4f}")

                # Save model
                if iteration > 0 and iteration in save_milestones:
                    if test_psnr >= best_psnr:
                        best_psnr = test_psnr
                        CONSOLE.print("[ITER {}] Saving best checkpoint".format(iteration))
                        model_path = os.path.join(sugar_checkpoint_path, f'best.pt')
                        sugar.save_model(path=model_path, iteration=iteration, aabb=[xyz_max, xyz_min], saabb=[sxyz_max, sxyz_min])
                        # torch.save((sugar.capture_added_gs()), model_path)
                if iteration in save_iteration:
                    model_path = os.path.join(sugar_checkpoint_path, f'iteration_{iteration}.pt')
                    sugar.save_model(path=model_path, iteration=iteration, aabb=[xyz_max, xyz_min], saabb=[sxyz_max, sxyz_min], optimizer_state_dict=optimizer.state_dict())

                # only allow dynamic gaussians increase
                if dynamic_start < iteration < densify_until_iter:
                    if opt.batch_size == 1:
                        gaussian_densifier.update_dy_densification_stats(viewspace_points, radii, visibility_filter)
                    else:
                        gaussian_densifier.dy_max_radii2D[dy_visibility_filter] = torch.max(gaussian_densifier.dy_max_radii2D[dy_visibility_filter],
                                                                                            dy_radii[dy_visibility_filter])
                        gaussian_densifier.update_dy_densification_stats_grad(batch_viewspace_dy_point_grad, dy_visibility_filter)

                        if iteration % densification_interval == 0:
                            # dy_num_thre = 100_000 if iteration < (dynamic_start + 500) else 150_000
                            dy_num_thre = 150_000  # 65_000
                            gaussian_densifier.densify_and_prune(dy_num_thre, densify_grad_threshold, prune_opacity_threshold,
                                                                 cameras_spatial_extent)

                            gaussian_densifier.progressive_decrease_dy_opacity()

                # Optimization step
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)


def sd_decouple_refined_times_wo_specular(args, coarse_checkpoint_path):
    # ====================Parameters====================
    opt = args.opt

    render_mesh_by_nvdiffrast = True

    # -----Log and save-----
    frame_idx = [math.ceil(opt.time_duration[0] * 30), math.ceil(opt.time_duration[1] * 30)]
    duration = frame_idx[1] - frame_idx[0]
    num_iterations = 100 * duration  # Changed
    save_milestones = [i for i in range(0, num_iterations+1, 500)]
    save_iteration = [3500]

    # ====================End of parameters====================
    # Vanilla 4DGS data
    dymodelparams = args.DyModelParams
    dyoptimizationparams = args.DyOptimizationParams
    dypipelineparams = args.DyPipelineParams

    # setting optimizer params
    dyoptimizationparams.iterations = num_iterations
    dyoptimizationparams.position_lr_max_steps = num_iterations

    # num_times = 30 * (opt.time_duration[1] - opt.time_duration[0])
    # CONSOLE.print(f"[Warning] train timestamps between {opt.time_duration[0]} to {opt.time_duration[1]}")

    # Bounding box
    if opt.bboxmin is None:
        use_custom_bbox = False
    else:
        if opt.bboxmax is None:
            raise ValueError("You need to specify both bboxmin and bboxmax.")
        use_custom_bbox = True

        # Parse bboxmin
        if opt.bboxmin[0] == '(':
            opt.bboxmin = opt.bboxmin[1:]
        if opt.bboxmin[-1] == ')':
            opt.bboxmin = opt.bboxmin[:-1]
        opt.bboxmin = tuple([float(x) for x in opt.bboxmin.split(",")])

        # Parse bboxmax
        if opt.bboxmax[0] == '(':
            opt.bboxmax = opt.bboxmax[1:]
        if opt.bboxmax[-1] == ')':
            opt.bboxmax = opt.bboxmax[:-1]
        opt.bboxmax = tuple([float(x) for x in opt.bboxmax.split(",")])

    if use_custom_bbox:
        fg_bbox_min = opt.bboxmin
        fg_bbox_max = opt.bboxmax

    n_vertices_in_fg = 300_000

    # surface_mesh_to_bind_full_path = os.path.join(coarse_checkpoint_path, args.ff_mesh_name)
    surface_mesh_to_bind_full_path = os.path.join(coarse_checkpoint_path, 'level03_decim300000_depth10.ply')
    assert os.path.exists(surface_mesh_to_bind_full_path), "ply file not found!"
    CONSOLE.print(f'Loading mesh to bind to: {surface_mesh_to_bind_full_path}...')
    o3d_mesh = o3d.io.read_triangle_mesh(surface_mesh_to_bind_full_path)

    # output dir
    frame_idx = [math.ceil(opt.time_duration[0] * 30), math.ceil(opt.time_duration[1] * 30)]
    dir_name = f"frame_{frame_idx[0]}_to_{frame_idx[1]}"

    sugar_checkpoint_path = os.path.join(opt.output_dir, 'sd_gs_mesh', opt.model_path.split("/")[-1], dir_name, f'{coarse_checkpoint_path.split("/")[-1]}_wo_specular')

    os.makedirs(sugar_checkpoint_path, exist_ok=True)

    CONSOLE.print("-----Parsed parameters-----")
    CONSOLE.print("Source path:", opt.source_path)
    # CONSOLE.print("   > Content:", len(os.listdir(source_path)))
    CONSOLE.print("Gaussian Splatting checkpoint path:", opt.model_path)
    # CONSOLE.print("   > Content:", len(os.listdir(gs_checkpoint_path)))
    CONSOLE.print("SUGAR checkpoint path:", sugar_checkpoint_path)
    CONSOLE.print("Surface mesh to bind to:", surface_mesh_to_bind_full_path)
    CONSOLE.print("Number of vertices in the foreground:", n_vertices_in_fg)
    if use_custom_bbox:
        CONSOLE.print("Foreground bounding box min:", fg_bbox_min)
        CONSOLE.print("Foreground bounding box max:", fg_bbox_max)
    CONSOLE.print("----------------------------")

    # ====================Load NeRF model and training data====================
    # Load dataset
    CONSOLE.print(f"Loading config {opt.model_path}...")
    nerfmodel = FourDSHGaussianSplattingWrapper(
        source_path=opt.source_path,
        output_path=opt.model_path,
        pipeline=opt.rdpip,
        model_params=dymodelparams,
        pipeline_params=dypipelineparams,
        opt_params=dyoptimizationparams,
        time_ordered=False,  # loading all images in timestamp-by-timestamp
        duration=opt.time_duration,
        rot_4d=opt.rot_4d,
        force_sh_3d=opt.force_sh_3d,
        num_pts=opt.num_pts,
        num_pts_ratio=opt.num_pts_ratio,
    )

    CONSOLE.print(f'{len(nerfmodel.train_cam_dataset)} training images detected.')

    CONSOLE.print(f'Camera resolution scaled to '
                  f'{nerfmodel.image_height} x {nerfmodel.image_width}'
                  )

    # ====================Initialize SuGaR model====================
    aabb = None
    if opt.resume:
        stage2_path = os.path.join(opt.output_dir, 'sd_gs_mesh', opt.model_path.split("/")[-1], dir_name, opt.refined_mesh_name)
        ckpt_path = os.path.join(stage2_path, 'iteration_3500.pt')
        assert os.path.exists(ckpt_path), f"the ckpt of ff model not found in {ckpt_path}"
        checkpoint = torch.load(ckpt_path, map_location='cuda')
        pre_iteration = checkpoint['iteration']
        CONSOLE.print(f'Resuming from iteration {pre_iteration}')
        optimizer_state = checkpoint['optimizer_state_dict']
        if 'aabb' in checkpoint.keys():
            aabb = checkpoint['aabb']
        state_dict = checkpoint['state_dict']
        dy_points = state_dict['_dy_points'].float().cuda()
        dy_colors = SH2RGB(state_dict['_dy_features_dc'].squeeze(dim=1)).float()
    else:
        CONSOLE.print('Loading ckpt from stage1')
        ff_rest_refined_ckpt = os.path.join(coarse_checkpoint_path, 'best_avg.pt')
        assert os.path.exists(ff_rest_refined_ckpt), f"the ckpt of ff model not found in {ff_rest_refined_ckpt}"
        checkpoint = torch.load(ff_rest_refined_ckpt, map_location='cuda')
        state_dict = checkpoint['state_dict']
        if 'aabb' in checkpoint.keys():
            aabb = checkpoint['aabb']
        dy_points = state_dict['_dy_points'].float().cuda()
        dy_colors = SH2RGB(state_dict['_dy_features_dc'].squeeze(dim=1)).float()

    opt.rgbfunction = opt.rgbfunction + '+hsg+deformation3'  # kplane, nerf2mesh
    pred_position = True
    sugar = SD_polymlp(
        nerfmodel=nerfmodel,
        rgbfunction=opt.rgbfunction,
        pipeline=opt.rdpip,
        points=torch.zeros(1),
        colors=torch.zeros(1),
        times=None,
        time_duration=opt.time_duration,
        deformation_method=opt.deformation_method,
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

    if not opt.resume:
        state_dict.pop('_points')
        state_dict.pop('all_densities')
        state_dict.pop('_scales')
        state_dict.pop('_quaternions')
        state_dict.pop('_features_dc')
        state_dict.pop('_features_rest')

        new_state_dict = OrderedDict()
        for k, v in state_dict.items():
            if 'pos_pred' in k:
                new_k = k.replace('pos_pred', 'dy_gs_predictor')
            else:
                new_k = k
            new_state_dict[new_k] = v

        load_result = sugar.load_state_dict(new_state_dict, strict=False)
    else:
        load_result = sugar.load_state_dict(state_dict, strict=True)
    if load_result.unexpected_keys:
        raise RuntimeError(f"Unexpected keys found: {load_result.unexpected_keys}")
    if load_result.missing_keys:
        CONSOLE.print(f"Missing keys ignored: {load_result.missing_keys}")

    if aabb is None:
        xyz_max = nerfmodel.pcd.points.max(axis=0)
        xyz_min = nerfmodel.pcd.points.min(axis=0)
    else:
        xyz_max = aabb[0]
        xyz_min = aabb[1]
    sugar.dy_gs_predictor.deformation.deformation_net.set_aabb(xyz_max, xyz_min)
    sxyz_max, sxyz_min = None, None
    if hasattr(sugar.color_field, 'hex_encoder'):
        sxyz_max = sugar._points.max(axis=0).values
        sxyz_max = sxyz_max.detach().cpu().numpy()
        sxyz_min = sugar._points.min(axis=0).values
        sxyz_min = sxyz_min.detach().cpu().numpy()
        sugar.color_field.hex_encoder.encoder.set_aabb(sxyz_max, sxyz_min)

    CONSOLE.print(f'SuGaR model has been initialized.')

    torch.cuda.empty_cache()

    # Compute scene extent
    cameras_spatial_extent = sugar.get_cameras_spatial_extent()

    # ====================Initialize optimizer====================
    if use_custom_bbox:
        bbox_radius = ((torch.tensor(fg_bbox_max) - torch.tensor(fg_bbox_min)).norm(dim=-1) / 2.).item()
    else:
        bbox_radius = cameras_spatial_extent
    spatial_lr_scale = 10. * bbox_radius / torch.tensor(n_vertices_in_fg).pow(1 / 2).item()
    print("Using as spatial_lr_scale:", spatial_lr_scale, "with bbox_radius:", bbox_radius, "and n_vertices_in_fg:", n_vertices_in_fg)

    opt_params = OptimizationParams(dyoptimizationparams)
    optimizer = Refined_PNDGaussianOptimizer(sugar, opt_params, spatial_lr_scale=spatial_lr_scale)
    if opt.resume:
        optimizer.load_state_dict(optimizer_state)

    # ====================Initialize densifier====================

    densification_interval = dyoptimizationparams.densification_interval  # 100
    densify_grad_threshold = dyoptimizationparams.densify_grad_threshold  # 0.0002
    prune_opacity_threshold = dyoptimizationparams.thresh_opa_prune  # 0.005

    gaussian_densifier = SD_Stage2Densifier(
        sugar_model=sugar,
        sugar_optimizer=optimizer,
        grad_threshold=0.0002,
        min_opacity=0.1,
        max_screen_size=20,
        scene_extent=cameras_spatial_extent,
        percent_dense=dyoptimizationparams.percent_dense,
    )
    CONSOLE.print("Dynamic Gaussian Densifier initialized.")

    # ====================Create dataloader====================
    training_dataset = nerfmodel.train_cam_dataset
    testing_dataset = nerfmodel.test_cam_dataset
    training_dataloader = DataLoader(training_dataset, batch_size=2, shuffle=True, num_workers=4,
                                     collate_fn=lambda x: x, pin_memory=True, drop_last=True)

    # ====================Start training====================
    # logger setup
    if opt.logger == 'wandb':
        import wandb
        wandb.login(key='local-21b7f10d89bb23699116769991b0535bb043afe5', host='http://192.168.1.172:8080')
        wandb.init(project="refine-sd-mesh-gs", name=f'{opt.model_path.split("/")[-1]}_wo_specular')
        logger = wandb
    elif opt.logger == 'tb':
        from torch.utils.tensorboard import SummaryWriter
        logger = SummaryWriter(sugar_checkpoint_path)
        CONSOLE.print("Using Tensorboard as logger")
    else:
        CONSOLE.print("Logger not available: not logging progress")
        logger = None

    _, gsRS, gsRasterizer = getrenderpip('train_original_2dgs')  # train_ours_hybrid

    sugar.train()
    sugar.color_field.train()

    num_iterations = 8000
    progress = Progress(
        console=CONSOLE
    )
    progress_task = progress.add_task(description="Refining", total=num_iterations)
    progress.start()

    best_psnr, best_avg_psnr = 0, 0
    iteration = 0
    dynamic_start = 501
    mesh_start = dynamic_start + 3000
    densify_until_iter = mesh_start
    co_start = mesh_start + 1000
    shading = 'albedo'
    if opt.resume:
        iteration = pre_iteration

    for epoch in range(999_999):
        if iteration >= num_iterations:
            sys.exit(0)

        # batch training
        for data in training_dataloader:
            iteration += 1

            # Update learning rates
            optimizer.update_learning_rate(iteration)

            batch_dy_point_grad, batch_dy_visibility_filter, batch_dy_radii = [], [], []
            # We iterate per image in batch
            for i in range(opt.batch_size):
                gt_image, gs_camera, p3d_camera = data[i]
                gt_image = gt_image.cuda()  # [3, w, h]
                gs_camera = gs_camera.cuda()
                p3d_camera = p3d_camera.cuda()

                mr_L1, mr_Lssim = 0., 0.
                # st_gs_outputs = sugar.render_image_3d_gaussian_rasterizer(
                #     nerf_camera=gs_camera,
                #     p3d_camera=p3d_camera,
                #     time_idx=None,
                #     iteration=iteration,
                #     verbose=False,
                #     bg_color_channel=None,
                #     render_canonical=False,
                #     pred_st_color=False,
                #     pred_position=pred_position,
                #     render_static_only=True,
                #     render_dynamic_only=False,
                #     return_2d_radii=True,
                #     return_dynamic_gs=False
                # )
                st_gs_outputs = sugar.render_static_by_2dgs_rasterizer(
                    nerf_camera=gs_camera,
                    p3d_camera=p3d_camera,
                    gsRS=gsRS,
                    gsRasterizer=gsRasterizer,
                    bg_color_channel=None,
                    pred_position=pred_position,
                    return_2d_radii=True,
                )

                if iteration <= dynamic_start:
                    L1 = l1_loss(st_gs_outputs["image"], gt_image)
                    Lssim = 1.0 - ssim(st_gs_outputs["image"], gt_image)
                    loss = (1.0 - dyoptimizationparams.lambda_dssim) * L1 + dyoptimizationparams.lambda_dssim * Lssim

                elif iteration > dynamic_start:
                    dy_gs_outputs = sugar.render_image_3d_gaussian_rasterizer(
                        nerf_camera=gs_camera,
                        p3d_camera=p3d_camera,
                        time_idx=None,
                        iteration=iteration,
                        verbose=False,
                        bg_color_channel=None,
                        render_canonical=False,
                        pred_st_color=False,
                        render_static_only=False,
                        render_dynamic_only=True,
                        return_dynamic_gs=True,
                        return_2d_radii=True
                    )
                    st_rgb = (1 - dy_gs_outputs["alpha"]) * st_gs_outputs["image"]
                    pred_rgb = dy_gs_outputs["image"] + st_rgb
                    pred_rgb = torch.clamp(pred_rgb, 0., 1.)
                    L1 = l1_loss(pred_rgb, gt_image)
                    Lssim = 1.0 - ssim(pred_rgb, gt_image)
                    loss = (1.0 - dyoptimizationparams.lambda_dssim) * L1 + dyoptimizationparams.lambda_dssim * Lssim

                    radii = dy_gs_outputs['radii']
                    visibility_filter = dy_gs_outputs['visibility_filter']
                    viewspace_points = dy_gs_outputs['viewspace_points']

                if iteration == mesh_start:
                    sugar.record_deformated_verts()
                if mesh_start < iteration < co_start:
                    mesh_outputs = sugar.render_image_nvdiffrast(gs_camera, p3d_camera, pred_position=pred_position, shading='albedo')
                    # 直接用真值，性能很差
                    # hy_pred_rgb = dy_gs_outputs["image"] + (1 - dy_gs_outputs["alpha"]) * mesh_outputs["image"]
                    # mr_L1 = l1_loss(hy_pred_rgb, gt_image)
                    # mr_Lssim = 1.0 - ssim(hy_pred_rgb, gt_image)

                    # 只用l1损失蒸馏不会梯度下降
                    # 出现很奇怪的颜色，过拟合？
                    mr_L1 = l1_loss(mesh_outputs["image"], st_gs_outputs["image"].detach())
                    mr_Lssim = 1.0 - ssim(mesh_outputs["image"], st_gs_outputs["image"].detach())
                    # mr_L1 = l1_loss(mesh_outputs["image"], st_rgb.detach())
                    # mr_Lssim = 1.0 - ssim(mesh_outputs["image"], st_rgb.detach())
                    loss = loss + (1.0 - dyoptimizationparams.lambda_dssim) * mr_L1 + dyoptimizationparams.lambda_dssim * mr_Lssim
                elif iteration >= co_start:
                # if iteration > mesh_start:
                    # join train albedo and specular
                    mesh_outputs = sugar.render_image_nvdiffrast(gs_camera, p3d_camera, pred_position=pred_position, shading='albedo')
                    hy_pred_rgb = dy_gs_outputs["image"] + (1 - dy_gs_outputs["alpha"]) * mesh_outputs["image"]
                    # hy_pred_rgb = dy_gs_outputs["image"] + mesh_outputs["image"]
                    hy_pred_rgb = torch.clamp(hy_pred_rgb, 0., 1.)
                    mr_L1 = l1_loss(hy_pred_rgb, gt_image)
                    mr_Lssim = 1.0 - ssim(hy_pred_rgb, gt_image)
                    loss = loss + (1.0 - dyoptimizationparams.lambda_dssim) * mr_L1 + dyoptimizationparams.lambda_dssim * mr_Lssim

                # loss dict used for logger
                losses = {'L1': L1.item(), 'Lssim': Lssim.item(), 'mr_L1': mr_L1, 'mr_Lssim': mr_Lssim}

                if iteration > dynamic_start:
                    # dynamic loss
                    mask = gs_camera.dynamic_mask
                    mask = mask.unsqueeze(0).repeat(3, 1, 1)
                    if iteration < co_start:
                        dyL1 = l1_loss_mask(pred_rgb * mask, gt_image * mask, mask)
                    else:
                        dyL1 = l1_loss_mask(hy_pred_rgb * mask, gt_image * mask, mask)
                    losses['dyL1'] = dyL1
                    loss = loss + dyL1

                    # hex tv loss
                    tv_loss = sugar.dy_gs_predictor.deformation.compute_regulation(plane_tv_weight=0.0002,
                                                                                   time_smoothness_weight=0.001,
                                                                                   l1_time_planes_weight=0.0001)
                    losses['Ltv'] = tv_loss
                    loss = loss + tv_loss

                    st_tv_loss = sugar.color_field.hex_encoder.compute_regulation(plane_tv_weight=0.0002,
                                                                                  time_smoothness_weight=0.001,
                                                                                  l1_time_planes_weight=0.0001)
                    losses['Lsttv'] = st_tv_loss
                    loss = loss + st_tv_loss

                    # size_mask = dy_gs_outputs['dy_scales'].max(dim=1).values > 0.12 * cameras_spatial_extent
                    # if size_mask.sum() > 0:
                    #     dy_scale = 0.1 * (dy_gs_outputs['dy_scales'][size_mask].max(dim=1).values - 0.12 * cameras_spatial_extent).mean()
                    #     losses['Lscale'] = dy_scale
                    #     loss = loss + dy_scale

                # surface loss
                use_surface_mesh_normal_consistency_loss = True
                surface_mesh = sugar.deformed_surface_mesh(pred_position=pred_position)
                if use_surface_mesh_normal_consistency_loss:
                    Lnormal = 0.1 * mesh_normal_consistency(surface_mesh)
                    loss = loss + Lnormal
                    losses['Lnormal'] = Lnormal

                # Update parameters
                loss = loss / opt.batch_size
                loss.backward()
                losses['loss'] = loss.item()

                # batch dict used for densification
                if iteration > dynamic_start and opt.batch_size > 1:
                    dy_points_grad = viewspace_points.grad
                    batch_dy_point_grad.append(torch.norm(dy_points_grad[:, :2], dim=-1))
                    batch_dy_radii.append(radii)
                    batch_dy_visibility_filter.append(visibility_filter)

            if iteration > dynamic_start and opt.batch_size > 1:
                dy_visibility_count = torch.stack(batch_dy_visibility_filter, 1).sum(1)
                dy_visibility_filter = dy_visibility_count > 0

                dy_radii = torch.stack(batch_dy_radii, 1).max(1)[0]

                batch_viewspace_dy_point_grad = torch.stack(batch_dy_point_grad, 1).sum(1)
                batch_viewspace_dy_point_grad[dy_visibility_filter] = batch_viewspace_dy_point_grad[dy_visibility_filter] * opt.batch_size / dy_visibility_count[dy_visibility_filter]
                batch_viewspace_dy_point_grad = batch_viewspace_dy_point_grad.unsqueeze(1)

            with torch.no_grad():
                # logger
                test_psnr, avg_psnr = logger_eval(args.logger, logger, iteration, losses, save_milestones,
                                                  training_dataset, testing_dataset, sugar, [gsRS, gsRasterizer],
                                                  render_canonical=False, pred_st_color=False, pred_position=pred_position, shading=shading)

                # Print loss
                progress.update(progress_task, advance=1,
                                description=f"I={iteration}, l1: {L1.item():4f}, Lssim: {Lssim.item():4f}, mr_L1: {mr_L1:4f}, mr_Lssim: {mr_Lssim:4f}")

                # Save model
                if iteration > 0 and iteration in save_milestones:
                    if test_psnr >= best_psnr:
                        best_psnr = test_psnr
                        CONSOLE.print("[ITER {}] Saving best checkpoint".format(iteration))
                        model_path = os.path.join(sugar_checkpoint_path, f'best.pt')
                        sugar.save_model(path=model_path, iteration=iteration, aabb=[xyz_max, xyz_min], saabb=[sxyz_max, sxyz_min])
                        # torch.save((sugar.capture_added_gs()), model_path)
                if iteration in save_iteration:
                    model_path = os.path.join(sugar_checkpoint_path, f'iteration_{iteration}.pt')
                    sugar.save_model(path=model_path, iteration=iteration, aabb=[xyz_max, xyz_min], saabb=[sxyz_max, sxyz_min], optimizer_state_dict=optimizer.state_dict())

                # only allow dynamic gaussians increase
                if dynamic_start < iteration < densify_until_iter:
                    if opt.batch_size == 1:
                        gaussian_densifier.update_dy_densification_stats(viewspace_points, radii, visibility_filter)
                    else:
                        gaussian_densifier.dy_max_radii2D[dy_visibility_filter] = torch.max(gaussian_densifier.dy_max_radii2D[dy_visibility_filter],
                                                                                            dy_radii[dy_visibility_filter])
                        gaussian_densifier.update_dy_densification_stats_grad(batch_viewspace_dy_point_grad, dy_visibility_filter)

                        if iteration % densification_interval == 0:
                            # dy_num_thre = 100_000 if iteration < (dynamic_start + 500) else 150_000
                            dy_num_thre = 150_000  # 65_000
                            gaussian_densifier.densify_and_prune(dy_num_thre, densify_grad_threshold, prune_opacity_threshold,
                                                                 cameras_spatial_extent)

                            gaussian_densifier.progressive_decrease_dy_opacity()

                # Optimization step
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)


def sd_decouple_refined_times_wo_distillation(args, coarse_checkpoint_path):
    # ====================Parameters====================
    opt = args.opt

    render_mesh_by_nvdiffrast = True

    # -----Log and save-----
    frame_idx = [math.ceil(opt.time_duration[0] * 30), math.ceil(opt.time_duration[1] * 30)]
    duration = frame_idx[1] - frame_idx[0]
    num_iterations = 100 * duration  # Changed
    save_milestones = [i for i in range(0, num_iterations+1, 500)]
    save_iteration = [3500]

    # ====================End of parameters====================
    # Vanilla 4DGS data
    dymodelparams = args.DyModelParams
    dyoptimizationparams = args.DyOptimizationParams
    dypipelineparams = args.DyPipelineParams

    # setting optimizer params
    dyoptimizationparams.iterations = num_iterations
    dyoptimizationparams.position_lr_max_steps = num_iterations

    # num_times = 30 * (opt.time_duration[1] - opt.time_duration[0])
    # CONSOLE.print(f"[Warning] train timestamps between {opt.time_duration[0]} to {opt.time_duration[1]}")

    # Bounding box
    if opt.bboxmin is None:
        use_custom_bbox = False
    else:
        if opt.bboxmax is None:
            raise ValueError("You need to specify both bboxmin and bboxmax.")
        use_custom_bbox = True

        # Parse bboxmin
        if opt.bboxmin[0] == '(':
            opt.bboxmin = opt.bboxmin[1:]
        if opt.bboxmin[-1] == ')':
            opt.bboxmin = opt.bboxmin[:-1]
        opt.bboxmin = tuple([float(x) for x in opt.bboxmin.split(",")])

        # Parse bboxmax
        if opt.bboxmax[0] == '(':
            opt.bboxmax = opt.bboxmax[1:]
        if opt.bboxmax[-1] == ')':
            opt.bboxmax = opt.bboxmax[:-1]
        opt.bboxmax = tuple([float(x) for x in opt.bboxmax.split(",")])

    if use_custom_bbox:
        fg_bbox_min = opt.bboxmin
        fg_bbox_max = opt.bboxmax

    n_vertices_in_fg = 300_000

    # surface_mesh_to_bind_full_path = os.path.join(coarse_checkpoint_path, args.ff_mesh_name)
    surface_mesh_to_bind_full_path = os.path.join(coarse_checkpoint_path, 'level03_decim300000_depth10.ply')
    assert os.path.exists(surface_mesh_to_bind_full_path), "ply file not found!"
    CONSOLE.print(f'Loading mesh to bind to: {surface_mesh_to_bind_full_path}...')
    o3d_mesh = o3d.io.read_triangle_mesh(surface_mesh_to_bind_full_path)

    # output dir
    frame_idx = [math.ceil(opt.time_duration[0] * 30), math.ceil(opt.time_duration[1] * 30)]
    dir_name = f"frame_{frame_idx[0]}_to_{frame_idx[1]}"

    sugar_checkpoint_path = os.path.join(opt.output_dir, 'sd_gs_mesh', opt.model_path.split("/")[-1], dir_name, f'{coarse_checkpoint_path.split("/")[-1]}_wo_distillation')

    os.makedirs(sugar_checkpoint_path, exist_ok=True)

    CONSOLE.print("-----Parsed parameters-----")
    CONSOLE.print("Source path:", opt.source_path)
    # CONSOLE.print("   > Content:", len(os.listdir(source_path)))
    CONSOLE.print("Gaussian Splatting checkpoint path:", opt.model_path)
    # CONSOLE.print("   > Content:", len(os.listdir(gs_checkpoint_path)))
    CONSOLE.print("SUGAR checkpoint path:", sugar_checkpoint_path)
    CONSOLE.print("Surface mesh to bind to:", surface_mesh_to_bind_full_path)
    CONSOLE.print("Number of vertices in the foreground:", n_vertices_in_fg)
    if use_custom_bbox:
        CONSOLE.print("Foreground bounding box min:", fg_bbox_min)
        CONSOLE.print("Foreground bounding box max:", fg_bbox_max)
    CONSOLE.print("----------------------------")

    # ====================Load NeRF model and training data====================
    # Load dataset
    CONSOLE.print(f"Loading config {opt.model_path}...")
    nerfmodel = FourDSHGaussianSplattingWrapper(
        source_path=opt.source_path,
        output_path=opt.model_path,
        pipeline=opt.rdpip,
        model_params=dymodelparams,
        pipeline_params=dypipelineparams,
        opt_params=dyoptimizationparams,
        time_ordered=False,  # loading all images in timestamp-by-timestamp
        duration=opt.time_duration,
        rot_4d=opt.rot_4d,
        force_sh_3d=opt.force_sh_3d,
        num_pts=opt.num_pts,
        num_pts_ratio=opt.num_pts_ratio,
    )

    CONSOLE.print(f'{len(nerfmodel.train_cam_dataset)} training images detected.')

    CONSOLE.print(f'Camera resolution scaled to '
                  f'{nerfmodel.image_height} x {nerfmodel.image_width}'
                  )

    # ====================Initialize SuGaR model====================
    aabb = None
    if opt.resume:
        stage2_path = os.path.join(opt.output_dir, 'sd_gs_mesh', opt.model_path.split("/")[-1], dir_name, opt.refined_mesh_name)
        ckpt_path = os.path.join(stage2_path, 'iteration_3500.pt')
        assert os.path.exists(ckpt_path), f"the ckpt of ff model not found in {ckpt_path}"
        checkpoint = torch.load(ckpt_path, map_location='cuda')
        pre_iteration = checkpoint['iteration']
        CONSOLE.print(f'Resuming from iteration {pre_iteration}')
        optimizer_state = checkpoint['optimizer_state_dict']
        if 'aabb' in checkpoint.keys():
            aabb = checkpoint['aabb']
        state_dict = checkpoint['state_dict']
        dy_points = state_dict['_dy_points'].float().cuda()
        dy_colors = SH2RGB(state_dict['_dy_features_dc'].squeeze(dim=1)).float()
    else:
        CONSOLE.print('Loading ckpt from stage1')
        ff_rest_refined_ckpt = os.path.join(coarse_checkpoint_path, 'best_avg.pt')
        assert os.path.exists(ff_rest_refined_ckpt), f"the ckpt of ff model not found in {ff_rest_refined_ckpt}"
        checkpoint = torch.load(ff_rest_refined_ckpt, map_location='cuda')
        state_dict = checkpoint['state_dict']
        if 'aabb' in checkpoint.keys():
            aabb = checkpoint['aabb']
        dy_points = state_dict['_dy_points'].float().cuda()
        dy_colors = SH2RGB(state_dict['_dy_features_dc'].squeeze(dim=1)).float()

    opt.rgbfunction = opt.rgbfunction + '+hsg+deformation3'  # kplane, nerf2mesh
    pred_position = True
    sugar = SD_polymlp(
        nerfmodel=nerfmodel,
        rgbfunction=opt.rgbfunction,
        pipeline=opt.rdpip,
        points=torch.zeros(1),
        colors=torch.zeros(1),
        times=None,
        time_duration=opt.time_duration,
        deformation_method=opt.deformation_method,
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

    if not opt.resume:
        state_dict.pop('_points')
        state_dict.pop('all_densities')
        state_dict.pop('_scales')
        state_dict.pop('_quaternions')
        state_dict.pop('_features_dc')
        state_dict.pop('_features_rest')

        new_state_dict = OrderedDict()
        for k, v in state_dict.items():
            if 'pos_pred' in k:
                new_k = k.replace('pos_pred', 'dy_gs_predictor')
            else:
                new_k = k
            new_state_dict[new_k] = v

        load_result = sugar.load_state_dict(new_state_dict, strict=False)
    else:
        load_result = sugar.load_state_dict(state_dict, strict=True)
    if load_result.unexpected_keys:
        raise RuntimeError(f"Unexpected keys found: {load_result.unexpected_keys}")
    if load_result.missing_keys:
        CONSOLE.print(f"Missing keys ignored: {load_result.missing_keys}")

    if aabb is None:
        xyz_max = nerfmodel.pcd.points.max(axis=0)
        xyz_min = nerfmodel.pcd.points.min(axis=0)
    else:
        xyz_max = aabb[0]
        xyz_min = aabb[1]
    sugar.dy_gs_predictor.deformation.deformation_net.set_aabb(xyz_max, xyz_min)
    sxyz_max, sxyz_min = None, None
    if hasattr(sugar.color_field, 'hex_encoder'):
        sxyz_max = sugar._points.max(axis=0).values
        sxyz_max = sxyz_max.detach().cpu().numpy()
        sxyz_min = sugar._points.min(axis=0).values
        sxyz_min = sxyz_min.detach().cpu().numpy()
        sugar.color_field.hex_encoder.encoder.set_aabb(sxyz_max, sxyz_min)

    CONSOLE.print(f'SuGaR model has been initialized.')

    torch.cuda.empty_cache()

    # Compute scene extent
    cameras_spatial_extent = sugar.get_cameras_spatial_extent()

    # ====================Initialize optimizer====================
    if use_custom_bbox:
        bbox_radius = ((torch.tensor(fg_bbox_max) - torch.tensor(fg_bbox_min)).norm(dim=-1) / 2.).item()
    else:
        bbox_radius = cameras_spatial_extent
    spatial_lr_scale = 10. * bbox_radius / torch.tensor(n_vertices_in_fg).pow(1 / 2).item()
    print("Using as spatial_lr_scale:", spatial_lr_scale, "with bbox_radius:", bbox_radius, "and n_vertices_in_fg:", n_vertices_in_fg)

    opt_params = OptimizationParams(dyoptimizationparams)
    optimizer = Refined_PNDGaussianOptimizer(sugar, opt_params, spatial_lr_scale=spatial_lr_scale)
    if opt.resume:
        optimizer.load_state_dict(optimizer_state)

    # ====================Initialize densifier====================

    densification_interval = dyoptimizationparams.densification_interval  # 100
    densify_grad_threshold = dyoptimizationparams.densify_grad_threshold  # 0.0002
    prune_opacity_threshold = dyoptimizationparams.thresh_opa_prune  # 0.005

    gaussian_densifier = SD_Stage2Densifier(
        sugar_model=sugar,
        sugar_optimizer=optimizer,
        grad_threshold=0.0002,
        min_opacity=0.1,
        max_screen_size=20,
        scene_extent=cameras_spatial_extent,
        percent_dense=dyoptimizationparams.percent_dense,
    )
    CONSOLE.print("Dynamic Gaussian Densifier initialized.")

    # ====================Create dataloader====================
    training_dataset = nerfmodel.train_cam_dataset
    testing_dataset = nerfmodel.test_cam_dataset
    training_dataloader = DataLoader(training_dataset, batch_size=2, shuffle=True, num_workers=4,
                                     collate_fn=lambda x: x, pin_memory=True, drop_last=True)

    # ====================Start training====================
    # logger setup
    if opt.logger == 'wandb':
        import wandb
        wandb.login(key='local-21b7f10d89bb23699116769991b0535bb043afe5', host='http://192.168.1.172:8080')
        wandb.init(project="refine-sd-mesh-gs", name=f'{opt.model_path.split("/")[-1]}_wo_distillation')
        logger = wandb
    elif opt.logger == 'tb':
        from torch.utils.tensorboard import SummaryWriter
        logger = SummaryWriter(sugar_checkpoint_path)
        CONSOLE.print("Using Tensorboard as logger")
    else:
        CONSOLE.print("Logger not available: not logging progress")
        logger = None

    _, gsRS, gsRasterizer = getrenderpip('train_original_2dgs')  # train_ours_hybrid

    sugar.train()
    sugar.color_field.train()

    num_iterations = 8000
    progress = Progress(
        console=CONSOLE
    )
    progress_task = progress.add_task(description="Refining", total=num_iterations)
    progress.start()

    best_psnr, best_avg_psnr = 0, 0
    iteration = 0
    dynamic_start = 501
    mesh_start = dynamic_start + 3000
    densify_until_iter = mesh_start
    co_start = mesh_start + 1000
    shading = 'full'
    if opt.resume:
        iteration = pre_iteration

    for epoch in range(999_999):
        if iteration >= num_iterations:
            sys.exit(0)

        # batch training
        for data in training_dataloader:
            iteration += 1

            # Update learning rates
            optimizer.update_learning_rate(iteration)

            batch_dy_point_grad, batch_dy_visibility_filter, batch_dy_radii = [], [], []
            # We iterate per image in batch
            for i in range(opt.batch_size):
                gt_image, gs_camera, p3d_camera = data[i]
                gt_image = gt_image.cuda()  # [3, w, h]
                gs_camera = gs_camera.cuda()
                p3d_camera = p3d_camera.cuda()

                mr_L1, mr_Lssim = 0., 0.

                # st_gs_outputs = sugar.render_static_by_2dgs_rasterizer(
                #     nerf_camera=gs_camera,
                #     p3d_camera=p3d_camera,
                #     gsRS=gsRS,
                #     gsRasterizer=gsRasterizer,
                #     bg_color_channel=None,
                #     pred_position=pred_position,
                #     return_2d_radii=True,
                # )
                mesh_outputs = sugar.render_image_nvdiffrast_pred_position(gs_camera, p3d_camera, pred_position=pred_position, shading='full')

                if iteration <= dynamic_start:
                    L1 = l1_loss(mesh_outputs["image"], gt_image)
                    Lssim = 1.0 - ssim(mesh_outputs["image"], gt_image)
                    loss = (1.0 - dyoptimizationparams.lambda_dssim) * L1 + dyoptimizationparams.lambda_dssim * Lssim

                elif iteration > dynamic_start:
                    dy_gs_outputs = sugar.render_image_3d_gaussian_rasterizer(
                        nerf_camera=gs_camera,
                        p3d_camera=p3d_camera,
                        time_idx=None,
                        iteration=iteration,
                        verbose=False,
                        bg_color_channel=None,
                        render_canonical=False,
                        pred_st_color=False,
                        render_static_only=False,
                        render_dynamic_only=True,
                        return_dynamic_gs=True,
                        return_2d_radii=True
                    )
                    st_rgb = (1 - dy_gs_outputs["alpha"]) * mesh_outputs["image"]
                    pred_rgb = dy_gs_outputs["image"] + st_rgb
                    pred_rgb = torch.clamp(pred_rgb, 0., 1.)
                    L1 = l1_loss(pred_rgb, gt_image)
                    Lssim = 1.0 - ssim(pred_rgb, gt_image)
                    loss = (1.0 - dyoptimizationparams.lambda_dssim) * L1 + dyoptimizationparams.lambda_dssim * Lssim

                    radii = dy_gs_outputs['radii']
                    visibility_filter = dy_gs_outputs['visibility_filter']
                    viewspace_points = dy_gs_outputs['viewspace_points']

                # if mesh_start < iteration < co_start:
                #     mesh_outputs = sugar.render_image_nvdiffrast(gs_camera, p3d_camera, pred_position=pred_position, shading='full')
                #     # 直接用真值，性能很差
                #     # hy_pred_rgb = dy_gs_outputs["image"] + (1 - dy_gs_outputs["alpha"]) * mesh_outputs["image"]
                #     # mr_L1 = l1_loss(hy_pred_rgb, gt_image)
                #     # mr_Lssim = 1.0 - ssim(hy_pred_rgb, gt_image)
                #
                #     # 只用l1损失蒸馏不会梯度下降
                #     # 出现很奇怪的颜色，过拟合？
                #     mr_L1 = l1_loss(mesh_outputs["image"], st_gs_outputs["image"].detach())
                #     mr_Lssim = 1.0 - ssim(mesh_outputs["image"], st_gs_outputs["image"].detach())
                #     # mr_L1 = l1_loss(mesh_outputs["image"], st_rgb.detach())
                #     # mr_Lssim = 1.0 - ssim(mesh_outputs["image"], st_rgb.detach())
                #     loss = loss + (1.0 - dyoptimizationparams.lambda_dssim) * mr_L1 + dyoptimizationparams.lambda_dssim * mr_Lssim
                # elif iteration >= co_start:
                #     # join train albedo and specular
                #     mesh_outputs = sugar.render_image_nvdiffrast(gs_camera, p3d_camera, pred_position=pred_position, shading='full')
                #     hy_pred_rgb = dy_gs_outputs["image"] + (1 - dy_gs_outputs["alpha"]) * mesh_outputs["image"]
                #     # hy_pred_rgb = dy_gs_outputs["image"] + mesh_outputs["image"]
                #     hy_pred_rgb = torch.clamp(hy_pred_rgb, 0., 1.)
                #     mr_L1 = l1_loss(hy_pred_rgb, gt_image)
                #     mr_Lssim = 1.0 - ssim(hy_pred_rgb, gt_image)
                #     loss = loss + (1.0 - dyoptimizationparams.lambda_dssim) * mr_L1 + dyoptimizationparams.lambda_dssim * mr_Lssim

                # loss dict used for logger
                losses = {'L1': L1.item(), 'Lssim': Lssim.item(), 'mr_L1': mr_L1, 'mr_Lssim': mr_Lssim}

                if 'specular' in mesh_outputs.keys():
                    # specular_mask = mesh_outputs['specular'] > 0.5
                    # if specular_mask.sum() > 0:
                    #     loss = loss + 0.1 * (mesh_outputs['specular'][specular_mask] - 0.5).mean()
                    Lspecular = 1e-5 * (mesh_outputs['specular'] ** 2).sum(-1).mean()
                    losses['Lspecular'] = Lspecular
                    loss = loss + Lspecular

                if iteration > dynamic_start:
                    # dynamic loss
                    mask = gs_camera.dynamic_mask
                    mask = mask.unsqueeze(0).repeat(3, 1, 1)

                    dyL1 = l1_loss_mask(pred_rgb * mask, gt_image * mask, mask)
                    losses['dyL1'] = dyL1
                    loss = loss + dyL1

                    # hex tv loss
                    tv_loss = sugar.dy_gs_predictor.deformation.compute_regulation(plane_tv_weight=0.0002,
                                                                                   time_smoothness_weight=0.001,
                                                                                   l1_time_planes_weight=0.0001)
                    losses['Ltv'] = tv_loss
                    loss = loss + tv_loss

                    st_tv_loss = sugar.color_field.hex_encoder.compute_regulation(plane_tv_weight=0.0002,
                                                                                  time_smoothness_weight=0.001,
                                                                                  l1_time_planes_weight=0.0001)
                    losses['Lsttv'] = st_tv_loss
                    loss = loss + st_tv_loss

                    # size_mask = dy_gs_outputs['dy_scales'].max(dim=1).values > 0.12 * cameras_spatial_extent
                    # if size_mask.sum() > 0:
                    #     dy_scale = 0.1 * (dy_gs_outputs['dy_scales'][size_mask].max(dim=1).values - 0.12 * cameras_spatial_extent).mean()
                    #     losses['Lscale'] = dy_scale
                    #     loss = loss + dy_scale

                # surface loss
                use_surface_mesh_normal_consistency_loss = True
                surface_mesh = sugar.deformed_surface_mesh(pred_position=pred_position)
                if use_surface_mesh_normal_consistency_loss:
                    Lnormal = 0.1 * mesh_normal_consistency(surface_mesh)
                    loss = loss + Lnormal
                    losses['Lnormal'] = Lnormal

                # Update parameters
                loss = loss / opt.batch_size
                loss.backward()
                losses['loss'] = loss.item()

                # batch dict used for densification
                if iteration > dynamic_start and opt.batch_size > 1:
                    dy_points_grad = viewspace_points.grad
                    batch_dy_point_grad.append(torch.norm(dy_points_grad[:, :2], dim=-1))
                    batch_dy_radii.append(radii)
                    batch_dy_visibility_filter.append(visibility_filter)

            if iteration > dynamic_start and opt.batch_size > 1:
                dy_visibility_count = torch.stack(batch_dy_visibility_filter, 1).sum(1)
                dy_visibility_filter = dy_visibility_count > 0

                dy_radii = torch.stack(batch_dy_radii, 1).max(1)[0]

                batch_viewspace_dy_point_grad = torch.stack(batch_dy_point_grad, 1).sum(1)
                batch_viewspace_dy_point_grad[dy_visibility_filter] = batch_viewspace_dy_point_grad[dy_visibility_filter] * opt.batch_size / dy_visibility_count[dy_visibility_filter]
                batch_viewspace_dy_point_grad = batch_viewspace_dy_point_grad.unsqueeze(1)

            with torch.no_grad():
                # logger
                test_psnr, avg_psnr = logger_eval(args.logger, logger, iteration, losses, save_milestones,
                                                  training_dataset, testing_dataset, sugar, [gsRS, gsRasterizer],
                                                  render_canonical=False, pred_st_color=False, pred_position=pred_position, shading=shading)

                # Print loss
                progress.update(progress_task, advance=1,
                                description=f"I={iteration}, l1: {L1.item():4f}, Lssim: {Lssim.item():4f}, mr_L1: {mr_L1:4f}, mr_Lssim: {mr_Lssim:4f}")

                # Save model
                if iteration > 0 and iteration in save_milestones:
                    if test_psnr >= best_psnr:
                        best_psnr = test_psnr
                        CONSOLE.print("[ITER {}] Saving best checkpoint".format(iteration))
                        model_path = os.path.join(sugar_checkpoint_path, f'best.pt')
                        sugar.save_model(path=model_path, iteration=iteration, aabb=[xyz_max, xyz_min], saabb=[sxyz_max, sxyz_min])
                        # torch.save((sugar.capture_added_gs()), model_path)
                if iteration in save_iteration:
                    model_path = os.path.join(sugar_checkpoint_path, f'iteration_{iteration}.pt')
                    sugar.save_model(path=model_path, iteration=iteration, aabb=[xyz_max, xyz_min], saabb=[sxyz_max, sxyz_min], optimizer_state_dict=optimizer.state_dict())

                # only allow dynamic gaussians increase
                if dynamic_start < iteration < densify_until_iter:
                    if opt.batch_size == 1:
                        gaussian_densifier.update_dy_densification_stats(viewspace_points, radii, visibility_filter)
                    else:
                        gaussian_densifier.dy_max_radii2D[dy_visibility_filter] = torch.max(gaussian_densifier.dy_max_radii2D[dy_visibility_filter],
                                                                                            dy_radii[dy_visibility_filter])
                        gaussian_densifier.update_dy_densification_stats_grad(batch_viewspace_dy_point_grad, dy_visibility_filter)

                        if iteration % densification_interval == 0:
                            # dy_num_thre = 100_000 if iteration < (dynamic_start + 500) else 150_000
                            dy_num_thre = 150_000  # 65_000
                            gaussian_densifier.densify_and_prune(dy_num_thre, densify_grad_threshold, prune_opacity_threshold,
                                                                 cameras_spatial_extent)

                            gaussian_densifier.progressive_decrease_dy_opacity()

                # Optimization step
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)


def sd_decouple_refined_times_base(args, coarse_checkpoint_path):
    # ====================Parameters====================
    opt = args.opt

    render_mesh_by_nvdiffrast = True

    # -----Log and save-----
    frame_idx = [math.ceil(opt.time_duration[0] * 30), math.ceil(opt.time_duration[1] * 30)]
    duration = frame_idx[1] - frame_idx[0]
    num_iterations = 100 * duration  # Changed
    save_milestones = [i for i in range(0, num_iterations+1, 500)]
    save_iteration = [3500]

    # ====================End of parameters====================
    # Vanilla 4DGS data
    dymodelparams = args.DyModelParams
    dyoptimizationparams = args.DyOptimizationParams
    dypipelineparams = args.DyPipelineParams

    # setting optimizer params
    dyoptimizationparams.iterations = num_iterations
    dyoptimizationparams.position_lr_max_steps = num_iterations

    # num_times = 30 * (opt.time_duration[1] - opt.time_duration[0])
    # CONSOLE.print(f"[Warning] train timestamps between {opt.time_duration[0]} to {opt.time_duration[1]}")

    # Bounding box
    if opt.bboxmin is None:
        use_custom_bbox = False
    else:
        if opt.bboxmax is None:
            raise ValueError("You need to specify both bboxmin and bboxmax.")
        use_custom_bbox = True

        # Parse bboxmin
        if opt.bboxmin[0] == '(':
            opt.bboxmin = opt.bboxmin[1:]
        if opt.bboxmin[-1] == ')':
            opt.bboxmin = opt.bboxmin[:-1]
        opt.bboxmin = tuple([float(x) for x in opt.bboxmin.split(",")])

        # Parse bboxmax
        if opt.bboxmax[0] == '(':
            opt.bboxmax = opt.bboxmax[1:]
        if opt.bboxmax[-1] == ')':
            opt.bboxmax = opt.bboxmax[:-1]
        opt.bboxmax = tuple([float(x) for x in opt.bboxmax.split(",")])

    if use_custom_bbox:
        fg_bbox_min = opt.bboxmin
        fg_bbox_max = opt.bboxmax

    n_vertices_in_fg = 300_000

    # surface_mesh_to_bind_full_path = os.path.join(coarse_checkpoint_path, args.ff_mesh_name)
    surface_mesh_to_bind_full_path = os.path.join(coarse_checkpoint_path, 'level03_decim300000_depth10.ply')
    assert os.path.exists(surface_mesh_to_bind_full_path), "ply file not found!"
    CONSOLE.print(f'Loading mesh to bind to: {surface_mesh_to_bind_full_path}...')
    o3d_mesh = o3d.io.read_triangle_mesh(surface_mesh_to_bind_full_path)

    # output dir
    frame_idx = [math.ceil(opt.time_duration[0] * 30), math.ceil(opt.time_duration[1] * 30)]
    dir_name = f"frame_{frame_idx[0]}_to_{frame_idx[1]}"

    sugar_checkpoint_path = os.path.join(opt.output_dir, 'sd_gs_mesh', opt.model_path.split("/")[-1], dir_name, f'{coarse_checkpoint_path.split("/")[-1]}_base')

    os.makedirs(sugar_checkpoint_path, exist_ok=True)

    CONSOLE.print("-----Parsed parameters-----")
    CONSOLE.print("Source path:", opt.source_path)
    # CONSOLE.print("   > Content:", len(os.listdir(source_path)))
    CONSOLE.print("Gaussian Splatting checkpoint path:", opt.model_path)
    # CONSOLE.print("   > Content:", len(os.listdir(gs_checkpoint_path)))
    CONSOLE.print("SUGAR checkpoint path:", sugar_checkpoint_path)
    CONSOLE.print("Surface mesh to bind to:", surface_mesh_to_bind_full_path)
    CONSOLE.print("Number of vertices in the foreground:", n_vertices_in_fg)
    if use_custom_bbox:
        CONSOLE.print("Foreground bounding box min:", fg_bbox_min)
        CONSOLE.print("Foreground bounding box max:", fg_bbox_max)
    CONSOLE.print("----------------------------")

    # ====================Load NeRF model and training data====================
    # Load dataset
    CONSOLE.print(f"Loading config {opt.model_path}...")
    nerfmodel = FourDSHGaussianSplattingWrapper(
        source_path=opt.source_path,
        output_path=opt.model_path,
        pipeline=opt.rdpip,
        model_params=dymodelparams,
        pipeline_params=dypipelineparams,
        opt_params=dyoptimizationparams,
        time_ordered=False,  # loading all images in timestamp-by-timestamp
        duration=opt.time_duration,
        rot_4d=opt.rot_4d,
        force_sh_3d=opt.force_sh_3d,
        num_pts=opt.num_pts,
        num_pts_ratio=opt.num_pts_ratio,
    )

    CONSOLE.print(f'{len(nerfmodel.train_cam_dataset)} training images detected.')

    CONSOLE.print(f'Camera resolution scaled to '
                  f'{nerfmodel.image_height} x {nerfmodel.image_width}'
                  )

    # ====================Initialize SuGaR model====================
    aabb = None
    if opt.resume:
        stage2_path = os.path.join(opt.output_dir, 'sd_gs_mesh', opt.model_path.split("/")[-1], dir_name, opt.refined_mesh_name)
        ckpt_path = os.path.join(stage2_path, 'iteration_3500.pt')
        assert os.path.exists(ckpt_path), f"the ckpt of ff model not found in {ckpt_path}"
        checkpoint = torch.load(ckpt_path, map_location='cuda')
        pre_iteration = checkpoint['iteration']
        CONSOLE.print(f'Resuming from iteration {pre_iteration}')
        optimizer_state = checkpoint['optimizer_state_dict']
        if 'aabb' in checkpoint.keys():
            aabb = checkpoint['aabb']
        state_dict = checkpoint['state_dict']
        dy_points = state_dict['_dy_points'].float().cuda()
        dy_colors = SH2RGB(state_dict['_dy_features_dc'].squeeze(dim=1)).float()
    else:
        CONSOLE.print('Loading ckpt from stage1')
        ff_rest_refined_ckpt = os.path.join(coarse_checkpoint_path, 'best_avg.pt')
        assert os.path.exists(ff_rest_refined_ckpt), f"the ckpt of ff model not found in {ff_rest_refined_ckpt}"
        checkpoint = torch.load(ff_rest_refined_ckpt, map_location='cuda')
        state_dict = checkpoint['state_dict']
        if 'aabb' in checkpoint.keys():
            aabb = checkpoint['aabb']
        dy_points = state_dict['_dy_points'].float().cuda()
        dy_colors = SH2RGB(state_dict['_dy_features_dc'].squeeze(dim=1)).float()

    opt.rgbfunction = opt.rgbfunction + '+hsg+deformation3'  # kplane, nerf2mesh
    pred_position = True
    sugar = SD_polymlp(
        nerfmodel=nerfmodel,
        rgbfunction=opt.rgbfunction,
        pipeline=opt.rdpip,
        points=torch.zeros(1),
        colors=torch.zeros(1),
        times=None,
        time_duration=opt.time_duration,
        deformation_method=opt.deformation_method,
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

    if not opt.resume:
        state_dict.pop('_points')
        state_dict.pop('all_densities')
        state_dict.pop('_scales')
        state_dict.pop('_quaternions')
        state_dict.pop('_features_dc')
        state_dict.pop('_features_rest')

        new_state_dict = OrderedDict()
        for k, v in state_dict.items():
            if 'pos_pred' in k:
                new_k = k.replace('pos_pred', 'dy_gs_predictor')
            else:
                new_k = k
            new_state_dict[new_k] = v

        load_result = sugar.load_state_dict(new_state_dict, strict=False)
    else:
        load_result = sugar.load_state_dict(state_dict, strict=True)
    if load_result.unexpected_keys:
        raise RuntimeError(f"Unexpected keys found: {load_result.unexpected_keys}")
    if load_result.missing_keys:
        CONSOLE.print(f"Missing keys ignored: {load_result.missing_keys}")

    if aabb is None:
        xyz_max = nerfmodel.pcd.points.max(axis=0)
        xyz_min = nerfmodel.pcd.points.min(axis=0)
    else:
        xyz_max = aabb[0]
        xyz_min = aabb[1]
    sugar.dy_gs_predictor.deformation.deformation_net.set_aabb(xyz_max, xyz_min)
    sxyz_max, sxyz_min = None, None
    if hasattr(sugar.color_field, 'hex_encoder'):
        sxyz_max = sugar._points.max(axis=0).values
        sxyz_max = sxyz_max.detach().cpu().numpy()
        sxyz_min = sugar._points.min(axis=0).values
        sxyz_min = sxyz_min.detach().cpu().numpy()
        sugar.color_field.hex_encoder.encoder.set_aabb(sxyz_max, sxyz_min)

    CONSOLE.print(f'SuGaR model has been initialized.')

    torch.cuda.empty_cache()

    # Compute scene extent
    cameras_spatial_extent = sugar.get_cameras_spatial_extent()

    # ====================Initialize optimizer====================
    if use_custom_bbox:
        bbox_radius = ((torch.tensor(fg_bbox_max) - torch.tensor(fg_bbox_min)).norm(dim=-1) / 2.).item()
    else:
        bbox_radius = cameras_spatial_extent
    spatial_lr_scale = 10. * bbox_radius / torch.tensor(n_vertices_in_fg).pow(1 / 2).item()
    print("Using as spatial_lr_scale:", spatial_lr_scale, "with bbox_radius:", bbox_radius, "and n_vertices_in_fg:", n_vertices_in_fg)

    opt_params = OptimizationParams(dyoptimizationparams)
    optimizer = Refined_PNDGaussianOptimizer(sugar, opt_params, spatial_lr_scale=spatial_lr_scale)
    if opt.resume:
        optimizer.load_state_dict(optimizer_state)

    # ====================Initialize densifier====================

    densification_interval = dyoptimizationparams.densification_interval  # 100
    densify_grad_threshold = dyoptimizationparams.densify_grad_threshold  # 0.0002
    prune_opacity_threshold = dyoptimizationparams.thresh_opa_prune  # 0.005

    gaussian_densifier = SD_Stage2Densifier(
        sugar_model=sugar,
        sugar_optimizer=optimizer,
        grad_threshold=0.0002,
        min_opacity=0.1,
        max_screen_size=20,
        scene_extent=cameras_spatial_extent,
        percent_dense=dyoptimizationparams.percent_dense,
    )
    CONSOLE.print("Dynamic Gaussian Densifier initialized.")

    # ====================Create dataloader====================
    training_dataset = nerfmodel.train_cam_dataset
    testing_dataset = nerfmodel.test_cam_dataset
    training_dataloader = DataLoader(training_dataset, batch_size=2, shuffle=True, num_workers=4,
                                     collate_fn=lambda x: x, pin_memory=True, drop_last=True)

    # ====================Start training====================
    # logger setup
    if opt.logger == 'wandb':
        import wandb
        wandb.login(key='local-21b7f10d89bb23699116769991b0535bb043afe5', host='http://192.168.1.172:8080')
        wandb.init(project="refine-sd-mesh-gs", name=f'{opt.model_path.split("/")[-1]}_base')
        logger = wandb
    elif opt.logger == 'tb':
        from torch.utils.tensorboard import SummaryWriter
        logger = SummaryWriter(sugar_checkpoint_path)
        CONSOLE.print("Using Tensorboard as logger")
    else:
        CONSOLE.print("Logger not available: not logging progress")
        logger = None

    _, gsRS, gsRasterizer = getrenderpip('train_original_2dgs')  # train_ours_hybrid

    sugar.train()
    sugar.color_field.train()

    num_iterations = 8000
    progress = Progress(
        console=CONSOLE
    )
    progress_task = progress.add_task(description="Refining", total=num_iterations)
    progress.start()

    best_psnr, best_avg_psnr = 0, 0
    iteration = 0
    dynamic_start = 501
    mesh_start = dynamic_start + 3000
    densify_until_iter = mesh_start
    co_start = mesh_start + 1000
    shading = 'albedo'
    if opt.resume:
        iteration = pre_iteration

    for epoch in range(999_999):
        if iteration >= num_iterations:
            sys.exit(0)

        # batch training
        for data in training_dataloader:
            iteration += 1

            # Update learning rates
            optimizer.update_learning_rate(iteration)

            batch_dy_point_grad, batch_dy_visibility_filter, batch_dy_radii = [], [], []
            # We iterate per image in batch
            for i in range(opt.batch_size):
                gt_image, gs_camera, p3d_camera = data[i]
                gt_image = gt_image.cuda()  # [3, w, h]
                gs_camera = gs_camera.cuda()
                p3d_camera = p3d_camera.cuda()

                mr_L1, mr_Lssim = 0., 0.

                # st_gs_outputs = sugar.render_static_by_2dgs_rasterizer(
                #     nerf_camera=gs_camera,
                #     p3d_camera=p3d_camera,
                #     gsRS=gsRS,
                #     gsRasterizer=gsRasterizer,
                #     bg_color_channel=None,
                #     pred_position=pred_position,
                #     return_2d_radii=True,
                # )
                mesh_outputs = sugar.render_image_nvdiffrast_pred_position(gs_camera, p3d_camera, pred_position=pred_position, shading=shading)

                if iteration <= dynamic_start:
                    L1 = l1_loss(mesh_outputs["image"], gt_image)
                    Lssim = 1.0 - ssim(mesh_outputs["image"], gt_image)
                    loss = (1.0 - dyoptimizationparams.lambda_dssim) * L1 + dyoptimizationparams.lambda_dssim * Lssim

                elif iteration > dynamic_start:
                    dy_gs_outputs = sugar.render_image_3d_gaussian_rasterizer(
                        nerf_camera=gs_camera,
                        p3d_camera=p3d_camera,
                        time_idx=None,
                        iteration=iteration,
                        verbose=False,
                        bg_color_channel=None,
                        render_canonical=False,
                        pred_st_color=False,
                        render_static_only=False,
                        render_dynamic_only=True,
                        return_dynamic_gs=True,
                        return_2d_radii=True
                    )
                    st_rgb = (1 - dy_gs_outputs["alpha"]) * mesh_outputs["image"]
                    pred_rgb = dy_gs_outputs["image"] + st_rgb
                    pred_rgb = torch.clamp(pred_rgb, 0., 1.)
                    L1 = l1_loss(pred_rgb, gt_image)
                    Lssim = 1.0 - ssim(pred_rgb, gt_image)
                    loss = (1.0 - dyoptimizationparams.lambda_dssim) * L1 + dyoptimizationparams.lambda_dssim * Lssim

                    radii = dy_gs_outputs['radii']
                    visibility_filter = dy_gs_outputs['visibility_filter']
                    viewspace_points = dy_gs_outputs['viewspace_points']

                # if mesh_start < iteration < co_start:
                #     mesh_outputs = sugar.render_image_nvdiffrast(gs_camera, p3d_camera, pred_position=pred_position, shading='full')
                #     # 直接用真值，性能很差
                #     # hy_pred_rgb = dy_gs_outputs["image"] + (1 - dy_gs_outputs["alpha"]) * mesh_outputs["image"]
                #     # mr_L1 = l1_loss(hy_pred_rgb, gt_image)
                #     # mr_Lssim = 1.0 - ssim(hy_pred_rgb, gt_image)
                #
                #     # 只用l1损失蒸馏不会梯度下降
                #     # 出现很奇怪的颜色，过拟合？
                #     mr_L1 = l1_loss(mesh_outputs["image"], st_gs_outputs["image"].detach())
                #     mr_Lssim = 1.0 - ssim(mesh_outputs["image"], st_gs_outputs["image"].detach())
                #     # mr_L1 = l1_loss(mesh_outputs["image"], st_rgb.detach())
                #     # mr_Lssim = 1.0 - ssim(mesh_outputs["image"], st_rgb.detach())
                #     loss = loss + (1.0 - dyoptimizationparams.lambda_dssim) * mr_L1 + dyoptimizationparams.lambda_dssim * mr_Lssim
                # elif iteration >= co_start:
                #     # join train albedo and specular
                #     mesh_outputs = sugar.render_image_nvdiffrast(gs_camera, p3d_camera, pred_position=pred_position, shading='full')
                #     hy_pred_rgb = dy_gs_outputs["image"] + (1 - dy_gs_outputs["alpha"]) * mesh_outputs["image"]
                #     # hy_pred_rgb = dy_gs_outputs["image"] + mesh_outputs["image"]
                #     hy_pred_rgb = torch.clamp(hy_pred_rgb, 0., 1.)
                #     mr_L1 = l1_loss(hy_pred_rgb, gt_image)
                #     mr_Lssim = 1.0 - ssim(hy_pred_rgb, gt_image)
                #     loss = loss + (1.0 - dyoptimizationparams.lambda_dssim) * mr_L1 + dyoptimizationparams.lambda_dssim * mr_Lssim

                # loss dict used for logger
                losses = {'L1': L1.item(), 'Lssim': Lssim.item(), 'mr_L1': mr_L1, 'mr_Lssim': mr_Lssim}

                # if 'specular' in mesh_outputs.keys():
                #     # specular_mask = mesh_outputs['specular'] > 0.5
                #     # if specular_mask.sum() > 0:
                #     #     loss = loss + 0.1 * (mesh_outputs['specular'][specular_mask] - 0.5).mean()
                #     Lspecular = 1e-5 * (mesh_outputs['specular'] ** 2).sum(-1).mean()
                #     losses['Lspecular'] = Lspecular
                #     loss = loss + Lspecular

                if iteration > dynamic_start:
                    # dynamic loss
                    mask = gs_camera.dynamic_mask
                    mask = mask.unsqueeze(0).repeat(3, 1, 1)

                    dyL1 = l1_loss_mask(pred_rgb * mask, gt_image * mask, mask)
                    losses['dyL1'] = dyL1
                    loss = loss + dyL1

                    # hex tv loss
                    tv_loss = sugar.dy_gs_predictor.deformation.compute_regulation(plane_tv_weight=0.0002,
                                                                                   time_smoothness_weight=0.001,
                                                                                   l1_time_planes_weight=0.0001)
                    losses['Ltv'] = tv_loss
                    loss = loss + tv_loss

                    st_tv_loss = sugar.color_field.hex_encoder.compute_regulation(plane_tv_weight=0.0002,
                                                                                  time_smoothness_weight=0.001,
                                                                                  l1_time_planes_weight=0.0001)
                    losses['Lsttv'] = st_tv_loss
                    loss = loss + st_tv_loss

                    # size_mask = dy_gs_outputs['dy_scales'].max(dim=1).values > 0.12 * cameras_spatial_extent
                    # if size_mask.sum() > 0:
                    #     dy_scale = 0.1 * (dy_gs_outputs['dy_scales'][size_mask].max(dim=1).values - 0.12 * cameras_spatial_extent).mean()
                    #     losses['Lscale'] = dy_scale
                    #     loss = loss + dy_scale

                # surface loss
                use_surface_mesh_normal_consistency_loss = True
                surface_mesh = sugar.deformed_surface_mesh(pred_position=pred_position)
                if use_surface_mesh_normal_consistency_loss:
                    Lnormal = 0.1 * mesh_normal_consistency(surface_mesh)
                    loss = loss + Lnormal
                    losses['Lnormal'] = Lnormal

                # Update parameters
                loss = loss / opt.batch_size
                loss.backward()
                losses['loss'] = loss.item()

                # batch dict used for densification
                if iteration > dynamic_start and opt.batch_size > 1:
                    dy_points_grad = viewspace_points.grad
                    batch_dy_point_grad.append(torch.norm(dy_points_grad[:, :2], dim=-1))
                    batch_dy_radii.append(radii)
                    batch_dy_visibility_filter.append(visibility_filter)

            if iteration > dynamic_start and opt.batch_size > 1:
                dy_visibility_count = torch.stack(batch_dy_visibility_filter, 1).sum(1)
                dy_visibility_filter = dy_visibility_count > 0

                dy_radii = torch.stack(batch_dy_radii, 1).max(1)[0]

                batch_viewspace_dy_point_grad = torch.stack(batch_dy_point_grad, 1).sum(1)
                batch_viewspace_dy_point_grad[dy_visibility_filter] = batch_viewspace_dy_point_grad[dy_visibility_filter] * opt.batch_size / dy_visibility_count[dy_visibility_filter]
                batch_viewspace_dy_point_grad = batch_viewspace_dy_point_grad.unsqueeze(1)

            with torch.no_grad():
                # logger
                test_psnr, avg_psnr = logger_eval(args.logger, logger, iteration, losses, save_milestones,
                                                  training_dataset, testing_dataset, sugar, [gsRS, gsRasterizer],
                                                  render_canonical=False, pred_st_color=False, pred_position=pred_position, shading=shading)

                # Print loss
                progress.update(progress_task, advance=1,
                                description=f"I={iteration}, l1: {L1.item():4f}, Lssim: {Lssim.item():4f}, mr_L1: {mr_L1:4f}, mr_Lssim: {mr_Lssim:4f}")

                # Save model
                if iteration > 0 and iteration in save_milestones:
                    if test_psnr >= best_psnr:
                        best_psnr = test_psnr
                        CONSOLE.print("[ITER {}] Saving best checkpoint".format(iteration))
                        model_path = os.path.join(sugar_checkpoint_path, f'best.pt')
                        sugar.save_model(path=model_path, iteration=iteration, aabb=[xyz_max, xyz_min], saabb=[sxyz_max, sxyz_min])
                        # torch.save((sugar.capture_added_gs()), model_path)
                if iteration in save_iteration:
                    model_path = os.path.join(sugar_checkpoint_path, f'iteration_{iteration}.pt')
                    sugar.save_model(path=model_path, iteration=iteration, aabb=[xyz_max, xyz_min], saabb=[sxyz_max, sxyz_min], optimizer_state_dict=optimizer.state_dict())

                # only allow dynamic gaussians increase
                if dynamic_start < iteration < densify_until_iter:
                    if opt.batch_size == 1:
                        gaussian_densifier.update_dy_densification_stats(viewspace_points, radii, visibility_filter)
                    else:
                        gaussian_densifier.dy_max_radii2D[dy_visibility_filter] = torch.max(gaussian_densifier.dy_max_radii2D[dy_visibility_filter],
                                                                                            dy_radii[dy_visibility_filter])
                        gaussian_densifier.update_dy_densification_stats_grad(batch_viewspace_dy_point_grad, dy_visibility_filter)

                        if iteration % densification_interval == 0:
                            # dy_num_thre = 100_000 if iteration < (dynamic_start + 500) else 150_000
                            dy_num_thre = 150_000  # 65_000
                            gaussian_densifier.densify_and_prune(dy_num_thre, densify_grad_threshold, prune_opacity_threshold,
                                                                 cameras_spatial_extent)

                            gaussian_densifier.progressive_decrease_dy_opacity()

                # Optimization step
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)


def sd_decouple_refined_times_base_100K(args, coarse_checkpoint_path):
    # ====================Parameters====================
    opt = args.opt

    render_mesh_by_nvdiffrast = True

    # -----Log and save-----
    frame_idx = [math.ceil(opt.time_duration[0] * 30), math.ceil(opt.time_duration[1] * 30)]
    duration = frame_idx[1] - frame_idx[0]
    num_iterations = 100 * duration  # Changed
    save_milestones = [i for i in range(0, num_iterations+1, 500)]
    save_iteration = [3500]

    # ====================End of parameters====================
    # Vanilla 4DGS data
    dymodelparams = args.DyModelParams
    dyoptimizationparams = args.DyOptimizationParams
    dypipelineparams = args.DyPipelineParams

    # setting optimizer params
    dyoptimizationparams.iterations = num_iterations
    dyoptimizationparams.position_lr_max_steps = num_iterations

    # num_times = 30 * (opt.time_duration[1] - opt.time_duration[0])
    # CONSOLE.print(f"[Warning] train timestamps between {opt.time_duration[0]} to {opt.time_duration[1]}")

    # Bounding box
    if opt.bboxmin is None:
        use_custom_bbox = False
    else:
        if opt.bboxmax is None:
            raise ValueError("You need to specify both bboxmin and bboxmax.")
        use_custom_bbox = True

        # Parse bboxmin
        if opt.bboxmin[0] == '(':
            opt.bboxmin = opt.bboxmin[1:]
        if opt.bboxmin[-1] == ')':
            opt.bboxmin = opt.bboxmin[:-1]
        opt.bboxmin = tuple([float(x) for x in opt.bboxmin.split(",")])

        # Parse bboxmax
        if opt.bboxmax[0] == '(':
            opt.bboxmax = opt.bboxmax[1:]
        if opt.bboxmax[-1] == ')':
            opt.bboxmax = opt.bboxmax[:-1]
        opt.bboxmax = tuple([float(x) for x in opt.bboxmax.split(",")])

    if use_custom_bbox:
        fg_bbox_min = opt.bboxmin
        fg_bbox_max = opt.bboxmax

    n_vertices_in_fg = 300_000

    # surface_mesh_to_bind_full_path = os.path.join(coarse_checkpoint_path, args.ff_mesh_name)
    surface_mesh_to_bind_full_path = os.path.join(coarse_checkpoint_path, 'level03_decim1000000_depth10.ply')
    assert os.path.exists(surface_mesh_to_bind_full_path), "ply file not found!"
    CONSOLE.print(f'Loading mesh to bind to: {surface_mesh_to_bind_full_path}...')
    o3d_mesh = o3d.io.read_triangle_mesh(surface_mesh_to_bind_full_path)

    # output dir
    frame_idx = [math.ceil(opt.time_duration[0] * 30), math.ceil(opt.time_duration[1] * 30)]
    dir_name = f"frame_{frame_idx[0]}_to_{frame_idx[1]}"

    sugar_checkpoint_path = os.path.join(opt.output_dir, 'sd_gs_mesh', opt.model_path.split("/")[-1], dir_name, f'{coarse_checkpoint_path.split("/")[-1]}_100K')

    os.makedirs(sugar_checkpoint_path, exist_ok=True)

    CONSOLE.print("-----Parsed parameters-----")
    CONSOLE.print("Source path:", opt.source_path)
    # CONSOLE.print("   > Content:", len(os.listdir(source_path)))
    CONSOLE.print("Gaussian Splatting checkpoint path:", opt.model_path)
    # CONSOLE.print("   > Content:", len(os.listdir(gs_checkpoint_path)))
    CONSOLE.print("SUGAR checkpoint path:", sugar_checkpoint_path)
    CONSOLE.print("Surface mesh to bind to:", surface_mesh_to_bind_full_path)
    CONSOLE.print("Number of vertices in the foreground:", n_vertices_in_fg)
    if use_custom_bbox:
        CONSOLE.print("Foreground bounding box min:", fg_bbox_min)
        CONSOLE.print("Foreground bounding box max:", fg_bbox_max)
    CONSOLE.print("----------------------------")

    # ====================Load NeRF model and training data====================
    # Load dataset
    CONSOLE.print(f"Loading config {opt.model_path}...")
    nerfmodel = FourDSHGaussianSplattingWrapper(
        source_path=opt.source_path,
        output_path=opt.model_path,
        pipeline=opt.rdpip,
        model_params=dymodelparams,
        pipeline_params=dypipelineparams,
        opt_params=dyoptimizationparams,
        time_ordered=False,  # loading all images in timestamp-by-timestamp
        duration=opt.time_duration,
        rot_4d=opt.rot_4d,
        force_sh_3d=opt.force_sh_3d,
        num_pts=opt.num_pts,
        num_pts_ratio=opt.num_pts_ratio,
    )

    CONSOLE.print(f'{len(nerfmodel.train_cam_dataset)} training images detected.')

    CONSOLE.print(f'Camera resolution scaled to '
                  f'{nerfmodel.image_height} x {nerfmodel.image_width}'
                  )

    # ====================Initialize SuGaR model====================
    aabb = None
    if opt.resume:
        stage2_path = os.path.join(opt.output_dir, 'sd_gs_mesh', opt.model_path.split("/")[-1], dir_name, opt.refined_mesh_name)
        ckpt_path = os.path.join(stage2_path, 'iteration_3500.pt')
        assert os.path.exists(ckpt_path), f"the ckpt of ff model not found in {ckpt_path}"
        checkpoint = torch.load(ckpt_path, map_location='cuda')
        pre_iteration = checkpoint['iteration']
        CONSOLE.print(f'Resuming from iteration {pre_iteration}')
        optimizer_state = checkpoint['optimizer_state_dict']
        if 'aabb' in checkpoint.keys():
            aabb = checkpoint['aabb']
        state_dict = checkpoint['state_dict']
        dy_points = state_dict['_dy_points'].float().cuda()
        dy_colors = SH2RGB(state_dict['_dy_features_dc'].squeeze(dim=1)).float()
    else:
        CONSOLE.print('Loading ckpt from stage1')
        ff_rest_refined_ckpt = os.path.join(coarse_checkpoint_path, 'best_avg.pt')
        assert os.path.exists(ff_rest_refined_ckpt), f"the ckpt of ff model not found in {ff_rest_refined_ckpt}"
        checkpoint = torch.load(ff_rest_refined_ckpt, map_location='cuda')
        state_dict = checkpoint['state_dict']
        if 'aabb' in checkpoint.keys():
            aabb = checkpoint['aabb']
        dy_points = state_dict['_dy_points'].float().cuda()
        dy_colors = SH2RGB(state_dict['_dy_features_dc'].squeeze(dim=1)).float()

    opt.rgbfunction = opt.rgbfunction + '+hsg+deformation3'  # kplane, nerf2mesh

    sugar = SD_polymlp(
        nerfmodel=nerfmodel,
        rgbfunction=opt.rgbfunction,
        pipeline=opt.rdpip,
        points=torch.zeros(1),
        colors=torch.zeros(1),
        times=None,
        time_duration=opt.time_duration,
        deformation_method=opt.deformation_method,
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

    if not opt.resume:
        state_dict.pop('_points')
        state_dict.pop('all_densities')
        state_dict.pop('_scales')
        state_dict.pop('_quaternions')
        state_dict.pop('_features_dc')
        state_dict.pop('_features_rest')

        new_state_dict = OrderedDict()
        for k, v in state_dict.items():
            if 'pos_pred' in k:
                new_k = k.replace('pos_pred', 'dy_gs_predictor')
            else:
                new_k = k
            new_state_dict[new_k] = v

        load_result = sugar.load_state_dict(new_state_dict, strict=False)
    else:
        load_result = sugar.load_state_dict(state_dict, strict=True)
    if load_result.unexpected_keys:
        raise RuntimeError(f"Unexpected keys found: {load_result.unexpected_keys}")
    if load_result.missing_keys:
        CONSOLE.print(f"Missing keys ignored: {load_result.missing_keys}")

    if aabb is None:
        xyz_max = nerfmodel.pcd.points.max(axis=0)
        xyz_min = nerfmodel.pcd.points.min(axis=0)
    else:
        xyz_max = aabb[0]
        xyz_min = aabb[1]
    sugar.dy_gs_predictor.deformation.deformation_net.set_aabb(xyz_max, xyz_min)
    sxyz_max, sxyz_min = None, None
    if hasattr(sugar.color_field, 'hex_encoder'):
        sxyz_max = sugar._points.max(axis=0).values
        sxyz_max = sxyz_max.detach().cpu().numpy()
        sxyz_min = sugar._points.min(axis=0).values
        sxyz_min = sxyz_min.detach().cpu().numpy()
        sugar.color_field.hex_encoder.encoder.set_aabb(sxyz_max, sxyz_min)

    CONSOLE.print(f'SuGaR model has been initialized.')

    torch.cuda.empty_cache()

    # Compute scene extent
    cameras_spatial_extent = sugar.get_cameras_spatial_extent()

    # ====================Initialize optimizer====================
    if use_custom_bbox:
        bbox_radius = ((torch.tensor(fg_bbox_max) - torch.tensor(fg_bbox_min)).norm(dim=-1) / 2.).item()
    else:
        bbox_radius = cameras_spatial_extent
    spatial_lr_scale = 10. * bbox_radius / torch.tensor(n_vertices_in_fg).pow(1 / 2).item()
    print("Using as spatial_lr_scale:", spatial_lr_scale, "with bbox_radius:", bbox_radius, "and n_vertices_in_fg:", n_vertices_in_fg)

    opt_params = OptimizationParams(dyoptimizationparams)
    optimizer = Refined_PNDGaussianOptimizer(sugar, opt_params, spatial_lr_scale=spatial_lr_scale)
    if opt.resume:
        optimizer.load_state_dict(optimizer_state)

    # ====================Initialize densifier====================

    densification_interval = dyoptimizationparams.densification_interval  # 100
    densify_grad_threshold = dyoptimizationparams.densify_grad_threshold  # 0.0002
    prune_opacity_threshold = dyoptimizationparams.thresh_opa_prune  # 0.005

    gaussian_densifier = SD_Stage2Densifier(
        sugar_model=sugar,
        sugar_optimizer=optimizer,
        grad_threshold=0.0002,
        min_opacity=0.1,
        max_screen_size=20,
        scene_extent=cameras_spatial_extent,
        percent_dense=dyoptimizationparams.percent_dense,
    )
    CONSOLE.print("Dynamic Gaussian Densifier initialized.")

    # ====================Create dataloader====================
    training_dataset = nerfmodel.train_cam_dataset
    testing_dataset = nerfmodel.test_cam_dataset
    training_dataloader = DataLoader(training_dataset, batch_size=2, shuffle=True, num_workers=4,
                                     collate_fn=lambda x: x, pin_memory=True, drop_last=True)

    # ====================Start training====================
    # logger setup
    if opt.logger == 'wandb':
        import wandb
        wandb.login(key='local-21b7f10d89bb23699116769991b0535bb043afe5', host='http://192.168.1.172:8080')
        wandb.init(project="refine-sd-mesh-gs", name=f'{opt.model_path.split("/")[-1]}_100K')
        logger = wandb
    elif opt.logger == 'tb':
        from torch.utils.tensorboard import SummaryWriter
        logger = SummaryWriter(sugar_checkpoint_path)
        CONSOLE.print("Using Tensorboard as logger")
    else:
        CONSOLE.print("Logger not available: not logging progress")
        logger = None

    _, gsRS, gsRasterizer = getrenderpip('train_original_2dgs')  # train_ours_hybrid

    sugar.train()
    sugar.color_field.train()

    num_iterations = 8000
    progress = Progress(
        console=CONSOLE
    )
    progress_task = progress.add_task(description="Refining", total=num_iterations)
    progress.start()

    best_psnr, best_avg_psnr = 0, 0
    iteration = 0
    dynamic_start = 501
    mesh_start = dynamic_start + 3000
    densify_until_iter = mesh_start
    co_start = mesh_start + 1000
    shading = 'full'
    if opt.resume:
        iteration = pre_iteration
    pred_position = False
    for epoch in range(999_999):
        if iteration >= num_iterations:
            sys.exit(0)

        # batch training
        for data in training_dataloader:
            iteration += 1

            # Update learning rates
            optimizer.update_learning_rate(iteration)

            batch_dy_point_grad, batch_dy_visibility_filter, batch_dy_radii = [], [], []
            # We iterate per image in batch
            for i in range(opt.batch_size):
                gt_image, gs_camera, p3d_camera = data[i]
                gt_image = gt_image.cuda()  # [3, w, h]
                gs_camera = gs_camera.cuda()
                p3d_camera = p3d_camera.cuda()

                mr_L1, mr_Lssim = 0., 0.
                # st_gs_outputs = sugar.render_image_3d_gaussian_rasterizer(
                #     nerf_camera=gs_camera,
                #     p3d_camera=p3d_camera,
                #     time_idx=None,
                #     iteration=iteration,
                #     verbose=False,
                #     bg_color_channel=None,
                #     render_canonical=False,
                #     pred_st_color=False,
                #     pred_position=pred_position,
                #     render_static_only=True,
                #     render_dynamic_only=False,
                #     return_2d_radii=True,
                #     return_dynamic_gs=False
                # )
                if iteration < co_start:
                    st_gs_outputs = sugar.render_static_by_2dgs_rasterizer(
                        nerf_camera=gs_camera,
                        p3d_camera=p3d_camera,
                        gsRS=gsRS,
                        gsRasterizer=gsRasterizer,
                        bg_color_channel=None,
                        pred_position=True,
                        return_2d_radii=True,
                    )
                else:
                    pred_position = True

                if iteration <= dynamic_start:
                    L1 = l1_loss(st_gs_outputs["image"], gt_image)
                    Lssim = 1.0 - ssim(st_gs_outputs["image"], gt_image)
                    loss = (1.0 - dyoptimizationparams.lambda_dssim) * L1 + dyoptimizationparams.lambda_dssim * Lssim

                elif iteration > dynamic_start:
                    dy_gs_outputs = sugar.render_image_3d_gaussian_rasterizer(
                        nerf_camera=gs_camera,
                        p3d_camera=p3d_camera,
                        time_idx=None,
                        iteration=iteration,
                        verbose=False,
                        bg_color_channel=None,
                        render_canonical=False,
                        pred_st_color=False,
                        render_static_only=False,
                        render_dynamic_only=True,
                        return_dynamic_gs=True,
                        return_2d_radii=True
                    )
                    if iteration < co_start:
                        st_rgb = (1 - dy_gs_outputs["alpha"]) * st_gs_outputs["image"]
                        pred_rgb = dy_gs_outputs["image"] + st_rgb
                        pred_rgb = torch.clamp(pred_rgb, 0., 1.)
                        L1 = l1_loss(pred_rgb, gt_image)
                        Lssim = 1.0 - ssim(pred_rgb, gt_image)
                        loss = (1.0 - dyoptimizationparams.lambda_dssim) * L1 + dyoptimizationparams.lambda_dssim * Lssim
                    else:
                        loss = 0.0

                    radii = dy_gs_outputs['radii']
                    visibility_filter = dy_gs_outputs['visibility_filter']
                    viewspace_points = dy_gs_outputs['viewspace_points']

                if iteration == mesh_start:
                    sugar.record_deformated_verts()
                if mesh_start < iteration < co_start:
                    mesh_outputs = sugar.render_image_nvdiffrast(gs_camera, p3d_camera, pred_position=pred_position, shading='full')
                    # 直接用真值，性能很差
                    # hy_pred_rgb = dy_gs_outputs["image"] + (1 - dy_gs_outputs["alpha"]) * mesh_outputs["image"]
                    # mr_L1 = l1_loss(hy_pred_rgb, gt_image)
                    # mr_Lssim = 1.0 - ssim(hy_pred_rgb, gt_image)

                    # 只用l1损失蒸馏不会梯度下降
                    # 出现很奇怪的颜色，过拟合？
                    mr_L1 = l1_loss(mesh_outputs["image"], st_gs_outputs["image"].detach())
                    mr_Lssim = 1.0 - ssim(mesh_outputs["image"], st_gs_outputs["image"].detach())
                    # mr_L1 = l1_loss(mesh_outputs["image"], st_rgb.detach())
                    # mr_Lssim = 1.0 - ssim(mesh_outputs["image"], st_rgb.detach())
                    loss = loss + (1.0 - dyoptimizationparams.lambda_dssim) * mr_L1 + dyoptimizationparams.lambda_dssim * mr_Lssim
                elif iteration >= co_start:
                # if iteration > mesh_start:
                    # join train albedo and specular
                    mesh_outputs = sugar.render_image_nvdiffrast(gs_camera, p3d_camera, pred_position=pred_position, shading='full')
                    hy_pred_rgb = dy_gs_outputs["image"] + (1 - dy_gs_outputs["alpha"]) * mesh_outputs["image"]
                    # hy_pred_rgb = dy_gs_outputs["image"] + mesh_outputs["image"]
                    hy_pred_rgb = torch.clamp(hy_pred_rgb, 0., 1.)
                    mr_L1 = l1_loss(hy_pred_rgb, gt_image)
                    mr_Lssim = 1.0 - ssim(hy_pred_rgb, gt_image)
                    loss = loss + (1.0 - dyoptimizationparams.lambda_dssim) * mr_L1 + dyoptimizationparams.lambda_dssim * mr_Lssim

                # loss dict used for logger
                losses = {'L1': L1.item(), 'Lssim': Lssim.item(), 'mr_L1': mr_L1, 'mr_Lssim': mr_Lssim}

                if iteration > mesh_start:
                    if 'specular' in mesh_outputs.keys():
                        # specular_mask = mesh_outputs['specular'] > 0.5
                        # if specular_mask.sum() > 0:
                        #     loss = loss + 0.1 * (mesh_outputs['specular'][specular_mask] - 0.5).mean()
                        Lspecular = 1e-5 * (mesh_outputs['specular'] ** 2).sum(-1).mean()
                        losses['Lspecular'] = Lspecular
                        loss = loss + Lspecular

                if iteration > dynamic_start:
                    # dynamic loss
                    mask = gs_camera.dynamic_mask
                    mask = mask.unsqueeze(0).repeat(3, 1, 1)
                    if iteration < co_start:
                        dyL1 = l1_loss_mask(pred_rgb * mask, gt_image * mask, mask)
                    else:
                        dyL1 = l1_loss_mask(hy_pred_rgb * mask, gt_image * mask, mask)
                    losses['dyL1'] = dyL1
                    loss = loss + dyL1

                    # hex tv loss
                    tv_loss = sugar.dy_gs_predictor.deformation.compute_regulation(plane_tv_weight=0.0002,
                                                                                   time_smoothness_weight=0.001,
                                                                                   l1_time_planes_weight=0.0001)
                    losses['Ltv'] = tv_loss
                    loss = loss + tv_loss

                    st_tv_loss = sugar.color_field.hex_encoder.compute_regulation(plane_tv_weight=0.0002,
                                                                                  time_smoothness_weight=0.001,
                                                                                  l1_time_planes_weight=0.0001)
                    losses['Lsttv'] = st_tv_loss
                    loss = loss + st_tv_loss

                    # size_mask = dy_gs_outputs['dy_scales'].max(dim=1).values > 0.12 * cameras_spatial_extent
                    # if size_mask.sum() > 0:
                    #     dy_scale = 0.1 * (dy_gs_outputs['dy_scales'][size_mask].max(dim=1).values - 0.12 * cameras_spatial_extent).mean()
                    #     losses['Lscale'] = dy_scale
                    #     loss = loss + dy_scale

                # surface loss
                use_surface_mesh_normal_consistency_loss = True
                surface_mesh = sugar.deformed_surface_mesh(pred_position=pred_position)
                if use_surface_mesh_normal_consistency_loss:
                    Lnormal = 0.1 * mesh_normal_consistency(surface_mesh)
                    loss = loss + Lnormal
                    losses['Lnormal'] = Lnormal

                # Update parameters
                loss = loss / opt.batch_size
                loss.backward()
                losses['loss'] = loss.item()

                # batch dict used for densification
                if iteration > dynamic_start and opt.batch_size > 1:
                    dy_points_grad = viewspace_points.grad
                    batch_dy_point_grad.append(torch.norm(dy_points_grad[:, :2], dim=-1))
                    batch_dy_radii.append(radii)
                    batch_dy_visibility_filter.append(visibility_filter)

            if iteration > dynamic_start and opt.batch_size > 1:
                dy_visibility_count = torch.stack(batch_dy_visibility_filter, 1).sum(1)
                dy_visibility_filter = dy_visibility_count > 0

                dy_radii = torch.stack(batch_dy_radii, 1).max(1)[0]

                batch_viewspace_dy_point_grad = torch.stack(batch_dy_point_grad, 1).sum(1)
                batch_viewspace_dy_point_grad[dy_visibility_filter] = batch_viewspace_dy_point_grad[dy_visibility_filter] * opt.batch_size / dy_visibility_count[dy_visibility_filter]
                batch_viewspace_dy_point_grad = batch_viewspace_dy_point_grad.unsqueeze(1)

            with torch.no_grad():
                # logger
                test_psnr, avg_psnr = logger_eval(args.logger, logger, iteration, losses, save_milestones,
                                                  training_dataset, testing_dataset, sugar, [gsRS, gsRasterizer],
                                                  render_canonical=False, pred_st_color=False, pred_position=pred_position, shading=shading)

                # Print loss
                progress.update(progress_task, advance=1,
                                description=f"I={iteration}, l1: {L1.item():4f}, Lssim: {Lssim.item():4f}, mr_L1: {mr_L1:4f}, mr_Lssim: {mr_Lssim:4f}")

                # Save model
                if iteration > 0 and iteration in save_milestones:
                    if test_psnr >= best_psnr:
                        best_psnr = test_psnr
                        CONSOLE.print("[ITER {}] Saving best checkpoint".format(iteration))
                        model_path = os.path.join(sugar_checkpoint_path, f'best.pt')
                        sugar.save_model(path=model_path, iteration=iteration, aabb=[xyz_max, xyz_min], saabb=[sxyz_max, sxyz_min])
                        # torch.save((sugar.capture_added_gs()), model_path)
                if iteration in save_iteration:
                    model_path = os.path.join(sugar_checkpoint_path, f'iteration_{iteration}.pt')
                    sugar.save_model(path=model_path, iteration=iteration, aabb=[xyz_max, xyz_min], saabb=[sxyz_max, sxyz_min], optimizer_state_dict=optimizer.state_dict())

                # only allow dynamic gaussians increase
                if dynamic_start < iteration < densify_until_iter:
                    if opt.batch_size == 1:
                        gaussian_densifier.update_dy_densification_stats(viewspace_points, radii, visibility_filter)
                    else:
                        gaussian_densifier.dy_max_radii2D[dy_visibility_filter] = torch.max(gaussian_densifier.dy_max_radii2D[dy_visibility_filter],
                                                                                            dy_radii[dy_visibility_filter])
                        gaussian_densifier.update_dy_densification_stats_grad(batch_viewspace_dy_point_grad, dy_visibility_filter)

                        if iteration % densification_interval == 0:
                            # dy_num_thre = 100_000 if iteration < (dynamic_start + 500) else 150_000
                            dy_num_thre = 150_000  # 65_000
                            gaussian_densifier.densify_and_prune(dy_num_thre, densify_grad_threshold, prune_opacity_threshold,
                                                                 cameras_spatial_extent)

                            gaussian_densifier.progressive_decrease_dy_opacity()

                # Optimization step
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)


def sd_decouple_refined_times_s(args, coarse_checkpoint_path):
    # ====================Parameters====================
    opt = args.opt

    render_mesh_by_nvdiffrast = True

    # -----Log and save-----
    frame_idx = [math.ceil(opt.time_duration[0] * 30), math.ceil(opt.time_duration[1] * 30)]
    duration = frame_idx[1] - frame_idx[0]
    num_iterations = 200 * duration  # Changed
    save_milestones = [i for i in range(0, num_iterations, 500)]
    save_iteration = [2000]

    # ====================End of parameters====================
    # Vanilla 4DGS data
    dymodelparams = args.DyModelParams
    dyoptimizationparams = args.DyOptimizationParams
    dypipelineparams = args.DyPipelineParams

    # setting optimizer params
    dyoptimizationparams.iterations = num_iterations
    dyoptimizationparams.position_lr_max_steps = num_iterations

    # num_times = 30 * (opt.time_duration[1] - opt.time_duration[0])
    # CONSOLE.print(f"[Warning] train timestamps between {opt.time_duration[0]} to {opt.time_duration[1]}")

    # Bounding box
    if opt.bboxmin is None:
        use_custom_bbox = False
    else:
        if opt.bboxmax is None:
            raise ValueError("You need to specify both bboxmin and bboxmax.")
        use_custom_bbox = True

        # Parse bboxmin
        if opt.bboxmin[0] == '(':
            opt.bboxmin = opt.bboxmin[1:]
        if opt.bboxmin[-1] == ')':
            opt.bboxmin = opt.bboxmin[:-1]
        opt.bboxmin = tuple([float(x) for x in opt.bboxmin.split(",")])

        # Parse bboxmax
        if opt.bboxmax[0] == '(':
            opt.bboxmax = opt.bboxmax[1:]
        if opt.bboxmax[-1] == ')':
            opt.bboxmax = opt.bboxmax[:-1]
        opt.bboxmax = tuple([float(x) for x in opt.bboxmax.split(",")])

    if use_custom_bbox:
        fg_bbox_min = opt.bboxmin
        fg_bbox_max = opt.bboxmax

    n_vertices_in_fg = 300_000

    # surface_mesh_to_bind_full_path = os.path.join(coarse_checkpoint_path, args.ff_mesh_name)
    surface_mesh_to_bind_full_path = os.path.join(coarse_checkpoint_path, 'level03_decim300000_depth10.ply')
    assert os.path.exists(surface_mesh_to_bind_full_path), "ply file not found!"
    CONSOLE.print(f'Loading mesh to bind to: {surface_mesh_to_bind_full_path}...')
    o3d_mesh = o3d.io.read_triangle_mesh(surface_mesh_to_bind_full_path)

    # output dir
    frame_idx = [math.ceil(opt.time_duration[0] * 30), math.ceil(opt.time_duration[1] * 30)]
    dir_name = f"frame_{frame_idx[0]}_to_{frame_idx[1]}"

    sugar_checkpoint_path = create_dir(os.path.join(opt.output_dir, 'sd_gs_mesh', opt.model_path.split("/")[-1], dir_name),
                                       coarse_checkpoint_path.split("/")[-1])
    os.makedirs(sugar_checkpoint_path, exist_ok=True)

    CONSOLE.print("-----Parsed parameters-----")
    CONSOLE.print("Source path:", opt.source_path)
    # CONSOLE.print("   > Content:", len(os.listdir(source_path)))
    CONSOLE.print("Gaussian Splatting checkpoint path:", opt.model_path)
    # CONSOLE.print("   > Content:", len(os.listdir(gs_checkpoint_path)))
    CONSOLE.print("SUGAR checkpoint path:", sugar_checkpoint_path)
    CONSOLE.print("Surface mesh to bind to:", surface_mesh_to_bind_full_path)
    CONSOLE.print("Number of vertices in the foreground:", n_vertices_in_fg)
    if use_custom_bbox:
        CONSOLE.print("Foreground bounding box min:", fg_bbox_min)
        CONSOLE.print("Foreground bounding box max:", fg_bbox_max)
    CONSOLE.print("----------------------------")

    # ====================Load NeRF model and training data====================
    # Load dataset
    CONSOLE.print(f"Loading config {opt.model_path}...")
    nerfmodel = FourDSHGaussianSplattingWrapper(
        source_path=opt.source_path,
        output_path=opt.model_path,
        pipeline=opt.rdpip,
        model_params=dymodelparams,
        pipeline_params=dypipelineparams,
        opt_params=dyoptimizationparams,
        time_ordered=False,  # loading all images in timestamp-by-timestamp
        duration=opt.time_duration,
        rot_4d=opt.rot_4d,
        force_sh_3d=opt.force_sh_3d,
        num_pts=opt.num_pts,
        num_pts_ratio=opt.num_pts_ratio,
    )

    CONSOLE.print(f'{len(nerfmodel.train_cam_dataset)} training images detected.')

    CONSOLE.print(f'Camera resolution scaled to '
                  f'{nerfmodel.image_height} x {nerfmodel.image_width}'
                  )

    # ====================Initialize SuGaR model====================
    CONSOLE.print('Loading ckpt')
    ff_rest_refined_ckpt = os.path.join(coarse_checkpoint_path, 'best.pt')
    assert os.path.exists(ff_rest_refined_ckpt), f"the ckpt of ff model not found in {ff_rest_refined_ckpt}"
    checkpoint = torch.load(ff_rest_refined_ckpt, map_location='cuda')
    state_dict = checkpoint['state_dict']
    dy_points = state_dict['_dy_points'].float().cuda()
    dy_colors = SH2RGB(state_dict['_dy_features_dc'].squeeze(dim=1)).float()

    opt.rgbfunction = opt.rgbfunction + '+sg'  # kplane, nerf2mesh, sg
    sugar = SD_polymlp(
        nerfmodel=nerfmodel,
        rgbfunction=opt.rgbfunction,
        pipeline=opt.rdpip,
        points=torch.zeros(1),
        colors=torch.zeros(1),
        times=None,
        time_duration=opt.time_duration,
        deformation_method=opt.deformation_method,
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

    state_dict.pop('_points')
    state_dict.pop('all_densities')
    state_dict.pop('_scales')
    state_dict.pop('_quaternions')
    state_dict.pop('_features_dc')
    state_dict.pop('_features_rest')

    new_state_dict = OrderedDict()
    for k, v in state_dict.items():
        if 'pos_pred' in k:
            new_k = k.replace('pos_pred', 'dy_gs_predictor')
        else:
            new_k = k
        new_state_dict[new_k] = v

    load_result = sugar.load_state_dict(new_state_dict, strict=False)
    if load_result.unexpected_keys:
        raise RuntimeError(f"Unexpected keys found: {load_result.unexpected_keys}")
    if load_result.missing_keys:
        CONSOLE.print(f"Missing keys ignored: {load_result.missing_keys}")

    xyz_max = nerfmodel.pcd.points.max(axis=0)
    xyz_min = nerfmodel.pcd.points.min(axis=0)
    sugar.dy_gs_predictor.deformation.deformation_net.set_aabb(xyz_max, xyz_min)
    if hasattr(sugar.color_field, 'deformation'):
        xyz_max = sugar._points.max(axis=0).values
        xyz_max = xyz_max.detach().cpu().numpy()
        xyz_min = sugar._points.min(axis=0).values
        xyz_min = xyz_min.detach().cpu().numpy()
        sugar.color_field.deformation.deformation_net.set_aabb(xyz_max, xyz_min)

    CONSOLE.print(f'SuGaR model has been initialized from ff model.')

    torch.cuda.empty_cache()

    # Compute scene extent
    cameras_spatial_extent = sugar.get_cameras_spatial_extent()

    # ====================Initialize optimizer====================
    if use_custom_bbox:
        bbox_radius = ((torch.tensor(fg_bbox_max) - torch.tensor(fg_bbox_min)).norm(dim=-1) / 2.).item()
    else:
        bbox_radius = cameras_spatial_extent
    spatial_lr_scale = 10. * bbox_radius / torch.tensor(n_vertices_in_fg).pow(1 / 2).item()
    print("Using as spatial_lr_scale:", spatial_lr_scale, "with bbox_radius:", bbox_radius, "and n_vertices_in_fg:", n_vertices_in_fg)

    opt_params = OptimizationParams(dyoptimizationparams)
    optimizer = Refined_PNDGaussianOptimizer(sugar, opt_params, spatial_lr_scale=spatial_lr_scale)
    # ====================Initialize densifier====================
    # gaussian_densifier = FFRestDensifier(
    #     sugar_model=sugar,
    #     sugar_optimizer=optimizer,
    #     grad_threshold=0.0002,
    #     min_opacity=0.1,
    #     max_screen_size=20,
    #     scene_extent=cameras_spatial_extent,
    #     percent_dense=dyoptimizationparams.percent_dense,
    # )
    # CONSOLE.print("Densifier initialized.")

    # ====================Create dataloader====================
    training_dataset = nerfmodel.train_cam_dataset
    testing_dataset = nerfmodel.test_cam_dataset

    training_dataloader = DataLoader(training_dataset, batch_size=2, shuffle=True, num_workers=4,
                                     collate_fn=lambda x: x, pin_memory=True, drop_last=True)

    # ====================Start training====================
    # logger setup
    # opt.logger = 'none'
    if opt.logger == 'wandb':
        import wandb
        wandb.init(project="refine-sd-mesh-gs")
        logger = wandb
    elif opt.logger == 'tb':
        from torch.utils.tensorboard import SummaryWriter
        logger = SummaryWriter(sugar_checkpoint_path)
        CONSOLE.print("Using Tensorboard as logger")
    else:
        CONSOLE.print("Logger not available: not logging progress")
        logger = None

    # if render_mesh_by_nvdiffrast:
    #     mesh_rasterizer = sugar.render_image_nvdiffrast
    # else:
    #     mesh_rasterizer = sugar.render_image_pytorch3d
    _, hybridgsRS, hybridgsRasterizer = getrenderpip('train_ours_3dsh')  # train_ours_hybrid

    sugar.train()
    sugar.color_field.train()

    progress = Progress(
        console=CONSOLE
    )
    progress_task = progress.add_task(description="Refining", total=num_iterations)
    progress.start()

    best_psnr, best_avg_psnr = 0, 0
    iteration = 0
    dynamic_start = 300
    stage_length = 300
    stage1 = dynamic_start + stage_length
    shading_model = ['fa', 'fs']

    for epoch in range(999_999):
        if iteration >= num_iterations:
            sys.exit(0)

        # batch training
        for data in training_dataloader:
            iteration += 1
            stage_idt = (iteration - stage1) // stage_length
            if stage_idt < 0:
                shading = 'albedo'
            else:
                shading = shading_model[stage_idt % len(shading_model)]

            # Update learning rates
            optimizer.update_learning_rate(iteration)

            # We iterate per image in batch
            for i in range(opt.batch_size):
                gt_image, gs_camera, p3d_camera = data[i]
                gt_image = gt_image.cuda()  # [3, w, h]
                gs_camera = gs_camera.cuda()
                p3d_camera = p3d_camera.cuda()

                mr_L1, mr_Lssim = 0., 0.

                mesh_outputs = sugar.render_image_nvdiffrast(gs_camera, p3d_camera, pred_position=False, shading=shading)

                if iteration <= dynamic_start:
                    L1 = l1_loss(mesh_outputs["image"], gt_image)
                    Lssim = 1.0 - ssim(mesh_outputs["image"], gt_image)
                    loss = (1.0 - dyoptimizationparams.lambda_dssim) * L1 + dyoptimizationparams.lambda_dssim * Lssim

                    # mr_L1 = l1_loss(mesh_outputs["image"], gt_image)
                    # mr_Lssim = 1.0 - ssim(mesh_outputs["image"], gt_image)
                    # loss = loss + (1.0 - dyoptimizationparams.lambda_dssim) * mr_L1 + dyoptimizationparams.lambda_dssim * mr_Lssim

                elif iteration > dynamic_start:
                    dy_gs_outputs = sugar.render_image_3d_gaussian_rasterizer(
                        nerf_camera=gs_camera,
                        p3d_camera=p3d_camera,
                        time_idx=None,
                        iteration=iteration,
                        verbose=False,
                        bg_color_channel=None,
                        render_canonical=False,
                        pred_st_color=False,
                        render_static_only=False,
                        render_dynamic_only=True,
                        return_dynamic_gs=True,
                        return_colors=True
                    )

                    pred_rgb = dy_gs_outputs["image"] + (1 - dy_gs_outputs["alpha"]) * mesh_outputs["image"]
                    L1 = l1_loss(pred_rgb, gt_image)
                    Lssim = 1.0 - ssim(pred_rgb, gt_image)
                    loss = (1.0 - dyoptimizationparams.lambda_dssim) * L1 + dyoptimizationparams.lambda_dssim * Lssim

                # loss dict used for logger
                losses = {'L1': L1.item(), 'Lssim': Lssim.item(), 'mr_L1': mr_L1, 'mr_Lssim': mr_Lssim}

                if iteration < dynamic_start:
                    specular_mask = mesh_outputs['specular'] > 0.5
                    if specular_mask.sum() > 0:
                        loss = loss + 0.1 * (mesh_outputs['specular'][specular_mask] - 0.5).mean()

                if iteration > dynamic_start:
                    # dynamic loss
                    mask = gs_camera.dynamic_mask
                    mask = mask.unsqueeze(0).repeat(3, 1, 1)
                    dyL1 = l1_loss_mask(pred_rgb * mask, gt_image * mask, mask)
                    losses['dyL1'] = dyL1
                    loss = loss + dyL1

                    # hex tv loss
                    tv_loss = sugar.dy_gs_predictor.deformation.compute_regulation(plane_tv_weight=0.0002,
                                                                                   time_smoothness_weight=0.001,
                                                                                   l1_time_planes_weight=0.0001)
                    losses['Ltv'] = tv_loss
                    loss = loss + tv_loss

                    size_mask = dy_gs_outputs['dy_scales'].max(dim=1).values > 0.12 * cameras_spatial_extent
                    if size_mask.sum() > 0:
                        dy_scale = 0.1 * (dy_gs_outputs['dy_scales'][size_mask].max(dim=1).values - 0.12 * cameras_spatial_extent).mean()
                        losses['Lscale'] = dy_scale
                        loss = loss + dy_scale

                # surface loss
                use_surface_mesh_normal_consistency_loss = True
                surface_mesh = sugar.deformed_surface_mesh(pred_position=False)
                if use_surface_mesh_normal_consistency_loss:
                    Lnormal = 0.1 * mesh_normal_consistency(surface_mesh)
                    loss = loss + Lnormal
                    losses['Lnormal'] = Lnormal

                # Update parameters
                loss = loss / opt.batch_size
                loss.backward()
                losses['loss'] = loss.item()

            with torch.no_grad():
                # logger
                test_psnr, avg_psnr = logger_eval(args.logger, logger, iteration, losses, [hybridgsRS, hybridgsRasterizer], save_milestones,
                                                  training_dataset, testing_dataset, sugar, sugar.render_image_3d_gaussian_rasterizer,
                                                  render_canonical=False, pred_st_color=False)

                # Print loss
                progress.update(progress_task, advance=1,
                                description=f"I={iteration}, l1: {L1.item():4f}, Lssim: {Lssim.item():4f}, mr_L1: {mr_L1:4f}, mr_Lssim: {mr_Lssim:4f}, shading:{shading}")

                # Save model
                if iteration > 0 and iteration in save_milestones:
                    if test_psnr >= best_psnr:
                        best_psnr = test_psnr
                        CONSOLE.print("[ITER {}] Saving best checkpoint".format(iteration))
                        model_path = os.path.join(sugar_checkpoint_path, f'best.pt')
                        sugar.save_model(path=model_path, iteration=iteration)
                        # torch.save((sugar.capture_added_gs()), model_path)
                if iteration in save_iteration:
                    model_path = os.path.join(sugar_checkpoint_path, f'iteration_{iteration}.pt')
                    sugar.save_model(path=model_path, iteration=iteration, optimizer_state_dict=optimizer.state_dict())

                # only update added gaussians
                # points_grad = gs_outputs['viewspace_points'].grad
                # if not hybrid_render:
                #     n_verts = len(sugar.points)
                #     radii = gs_outputs['radii'][n_verts:]
                #     gaussian_densifier.update_densification_stats(points_grad[n_verts:, :2], radii, visibility_filter=radii > 0)
                # else:
                #     radii = gs_outputs['radii']
                #     gaussian_densifier.update_densification_stats(points_grad[:, :2], radii, visibility_filter=radii > 0)
                # if iteration > 200 and iteration % 200 == 0:
                #     size_threshold = 20 if iteration > 300 else None
                #     gaussian_densifier.densify_and_prune(iteration, 0.0002, 0.01,
                #                                          cameras_spatial_extent, size_threshold, limit=200, smaller=False)

                # Optimization step
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
