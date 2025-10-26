import os
import random
import sys
import time
from random import randint
import math

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision.utils import make_grid
from pytorch3d.transforms import quaternion_apply, quaternion_invert
from pytorch3d.ops import knn_points
import open3d as o3d

from rich.console import Console
from rich.progress import Progress, MofNCompleteColumn

from thirdparty.gaussian_splatting.utils.image_utils import psnr, easy_cmap

from edgegaussian_scene.gs_model import FourDSHGaussianSplattingWrapper
from edgegaussian_scene.edgegaussian_densifier import SD_2dgsDensifier, SD_PolyDensifier, SD_MSDensifier, SD_BlurDensifier, SD_MSDyDensifier
from edgegaussian_scene.decouple_gaussian_model import SuGaR as SD_hexgs
from edgegaussian_scene.poly_mlp_decouple_model import SuGaR as SD_polymlp
from edgegaussian_scene.edgegaussian_optimizer import OptimizationParams, PNDGaussianOptimizer, \
    Refined_PNDGaussianOptimizer
from edgegaussian_utils.loss_utils import ssim, l1_loss, l1_loss_mask, l2_loss
from edgegaussian_utils.general_utils import create_dir
from edgegaussian_utils.spherical_harmonics import SH2RGB


CONSOLE = Console(width=120)


def logger_eval(logger_type, logger, iteration, loss_dict, time_idx_dict, testing_iterations, train_dataset, test_dataset, gaussian, renderer, render_canonical=False, pred_st_color=False):
    if logger_type == 'wandb':
        logger.log({'train_loss_patches/l1_loss': loss_dict['L1']}, step=iteration)
        logger.log({'train_loss_patches/ssim_loss': loss_dict['Lssim']}, step=iteration)
        logger.log({'train_loss_patches/dyl1_loss': loss_dict['dyL1']}, step=iteration)
        # logger.log({'train_loss_patches/rgb_loss': loss_dict['Lrgb']}, step=iteration)
        logger.log({'train_loss_patches/total_loss': loss_dict['loss']}, step=iteration)
        logger.log({'train_loss_patches/st_points': gaussian.n_st_points}, step=iteration)
        logger.log({'train_loss_patches/dy_points': gaussian.n_dy_points}, step=iteration)

        if "Ltime" in loss_dict:
            logger.log({'train_loss_patches/time_loss': loss_dict['Ltime'].item()}, step=iteration)
        if "Lentropy" in loss_dict:
            logger.log({'train_loss_patches/entropy_loss': loss_dict['Lentropy'].item()}, step=iteration)
        if "Lmaringalt" in loss_dict:
            logger.log({'train_loss_patches/maringalt_loss': loss_dict['Lmaringalt'].item()}, step=iteration)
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
    elif logger_type == 'tb':
        logger.add_scalar('train_loss_patches/l1_loss', loss_dict['L1'], iteration)
        logger.add_scalar('train_loss_patches/ssim_loss', loss_dict['Lssim'], iteration)
        logger.add_scalar('train_loss_patches/dyl1_loss', loss_dict['dyL1'], iteration)
        logger.add_scalar('train_loss_patches/total_loss', loss_dict['loss'], iteration)
        logger.add_scalar('train_loss_patches/st_points', gaussian.n_st_points, iteration)
        logger.add_scalar('train_loss_patches/dy_points', gaussian.n_dy_points, iteration)

        if "Ltime" in loss_dict:
            logger.add_scalar('train_loss_patches/time_loss', loss_dict['Ltime'].item(), iteration)
        if "Lentropy" in loss_dict:
            logger.add_scalar('train_loss_patches/entropy_loss', loss_dict['Lentropy'].item(), iteration)
        if "Lmaringalt" in loss_dict:
            logger.add_scalar('train_loss_patches/maringalt_loss', loss_dict['Lmaringalt'].item(), iteration)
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
        if "Ldy_st" in loss_dict:
            logger.add_scalar('train_loss_patches/dy_st_loss', loss_dict['Ldy_st'].item(), iteration)
        if 'Lstst' in loss_dict:
            logger.add_scalar('train_loss_patches/st_st_loss', loss_dict['Lstst'].item(), iteration)
        if "Lscale" in loss_dict:
            logger.add_scalar('train_loss_patches/scale_loss', loss_dict['Lscale'].item(), iteration)
        if "Ltv" in loss_dict:
            logger.add_scalar('train_loss_patches/tv_loss', loss_dict['Ltv'].item(), iteration)
        if "Lsttv" in loss_dict:
            logger.add_scalar('train_loss_patches/tv_loss', loss_dict['Lsttv'].item(), iteration)

    psnr_test_iter = 0.0
    avg_psnr = 0.0
    # Report test and samples of training set
    if iteration in testing_iterations:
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
                msssim_test = 0.0
                for idx, batch_data in enumerate(config['cameras']):
                    gt_image, viewpoint, p3d_camera = batch_data
                    gt_image = gt_image.cuda()
                    viewpoint = viewpoint.cuda()
                    p3d_camera = p3d_camera.cuda()

                    render_pkg = renderer(
                        nerf_camera=viewpoint,
                        p3d_camera=p3d_camera,
                        time_idx=None,
                        iteration=iteration,
                        bg_color_channel=None,
                        pred_st_color=pred_st_color,
                        render_canonical=render_canonical,
                        return_opacities=True,
                    )

                    dy_render = renderer(
                        nerf_camera=viewpoint,
                        p3d_camera=p3d_camera,
                        time_idx=None,
                        iteration=iteration,
                        render_dynamic_only=True,
                        bg_color_channel=None,
                        pred_st_color=False,
                        render_canonical=render_canonical,
                        return_opacities=True,
                    )

                    image = torch.clamp(render_pkg["image"], 0.0, 1.0)
                    # depth = easy_cmap(render_pkg['depth'][0])
                    # alpha = torch.clamp(render_pkg['alpha'], 0.0, 1.0).repeat(3, 1, 1)

                    dy_image = torch.clamp(dy_render["image"], 0.0, 1.0)
                    # dy_depth = easy_cmap(dy_render['depth'][0])

                    if logger and (idx % 30 == 0):
                        # grid = [gt_image, image, dy_image, alpha, depth, dy_depth]
                        grid = [gt_image, image, dy_image]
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

                psnr_test /= len(config['cameras'])
                l1_test /= len(config['cameras'])
                ssim_test /= len(config['cameras'])
                # msssim_test /= len(config['cameras'])
                CONSOLE.print(
                    "[ITER {}] Evaluating {}: PSNR {}".format(iteration, config['name'], psnr_test))
                if logger_type == 'wandb':
                    logger.log({config['name'] + '/loss_viewpoint - l1_loss': l1_test}, step=iteration)
                    logger.log({config['name'] + '/loss_viewpoint - psnr': psnr_test}, step=iteration)
                    logger.log({config['name'] + '/loss_viewpoint - ssim': ssim_test}, step=iteration)
                elif logger_type == 'tb':
                    logger.add_scalar(config['name'] + '/loss_viewpoint - l1_loss', l1_test, iteration)
                    logger.add_scalar(config['name'] + '/loss_viewpoint - psnr', psnr_test, iteration)
                    logger.add_scalar(config['name'] + '/loss_viewpoint - ssim', ssim_test, iteration)

                if config['name'] == 'test':
                    psnr_test_iter = psnr_test.item()
                if config['name'] == 'train':
                    psnr_train_eval = psnr_test.item()

        avg_psnr = (psnr_test_iter + psnr_train_eval) / 2.
    torch.cuda.empty_cache()
    return psnr_test_iter, avg_psnr


def sd_decouple_tdgs_trainer(args):
    # ====================Parameters====================
    opt = args.opt

    # Regularization
    normal_regularization = False
    dist_regularization = False
    dynamic_mask_regularization = True
    hexplane = True if opt.deformation_method == 'hex' else False
    enforce_entropy_regularization = False
    if enforce_entropy_regularization:
        start_entropy_regularization_from = 5000  # 7000
        end_entropy_regularization_at = 10_000  # 9000
        entropy_regularization_factor = 0.1

    start_normal_regularization_from = 6100
    start_depth_distortion_regularization_from = 1000

    # not bind_to_surface_mesh in this stage
    o3d_mesh = None

    # Opacity management
    prune_low_opacity_gaussians_interval = []  # [6000, 7000, 9_000]
    prune_hard_opacity_threshold = 0.5

    # parameters from config file
    dymodelparams = args.DyModelParams
    dyoptimizationparams = args.DyOptimizationParams
    dypipelineparams = args.DyPipelineParams

    #
    num_iterations = dyoptimizationparams.iterations
    if enforce_entropy_regularization:
        end_entropy_regularization_at = num_iterations
    # -----Log and save-----
    save_milestones = [i for i in range(0, num_iterations+1, 500)]
    save_iteration = [7000]

    # Densifier and pruning
    densify_from_iter = dyoptimizationparams.densify_from_iter  # 100
    densify_until_iter = dyoptimizationparams.densify_until_iter  # 15_000

    densification_interval = dyoptimizationparams.densification_interval  # 100
    opacity_reset_interval = dyoptimizationparams.opacity_reset_interval  # 3000
    densify_grad_threshold = dyoptimizationparams.densify_grad_threshold  # 0.0002
    prune_opacity_threshold = dyoptimizationparams.thresh_opa_prune  # 0.005
    # ====================End of parameters====================

    opt.output_dir = os.path.join(opt.output_dir, "sd_gs", opt.model_path.split("/")[-1])

    # Creates save directory if it does not exist
    sugar_checkpoint_path = f'normXX_distYY'.replace(
        'XX', str(dyoptimizationparams.lambda_normal).replace('.', '')
        ).replace('YY', str(dyoptimizationparams.lambda_dist).replace('.', ''))
    os.makedirs(opt.output_dir, exist_ok=True)
    sugar_checkpoint_path = create_dir(opt.output_dir, sugar_checkpoint_path)
    os.makedirs(sugar_checkpoint_path, exist_ok=True)

    CONSOLE.print("-----Parsed parameters-----")
    CONSOLE.print("Source path:", )
    CONSOLE.print("Gaussian Splatting checkpoint path:", opt.model_path)
    CONSOLE.print("SUGAR checkpoint path:", sugar_checkpoint_path)
    CONSOLE.print("---------------------------")

    # ====================Load NeRF model and training data====================
    # -----Model parameters-----
    initialize_from_trained_3dgs = not dymodelparams.init_from_pcd
    sh_warmup = dymodelparams.init_from_pcd

    # Load dataset and 4dsh gaussian model
    CONSOLE.print(f"\nLoading config {opt.model_path}...")
    nerfmodel = FourDSHGaussianSplattingWrapper(
        source_path=opt.source_path,
        output_path=opt.model_path,
        pipeline=opt.rdpip,
        model_params=dymodelparams,
        pipeline_params=dypipelineparams,
        opt_params=dyoptimizationparams,
        time_ordered=False,
        duration=opt.time_duration,
        rot_4d=opt.rot_4d,
        force_sh_3d=opt.force_sh_3d,
        num_pts=opt.num_pts,
        num_pts_ratio=opt.num_pts_ratio,
        )
    # time_idx_dict = {value: idx for idx, value in enumerate(timestamps)}
    CONSOLE.print(f'{len(nerfmodel.train_cam_dataset)} training images detected.')

    CONSOLE.print(f'\n Camera resolution scaled to '
          f'{nerfmodel.image_height} x {nerfmodel.image_width}'
    )

    CONSOLE.print("Initializing model from colmap point cloud")
    points = torch.tensor(np.asarray(nerfmodel.pcd.points)).float().cuda()
    features_dc = torch.tensor(np.asarray(nerfmodel.pcd.colors)).float()
    sh_channels = 0

    # ====================Initialize SuGaR model====================
    # Construct SuGaR model
    sugar = SD_polymlp(
        nerfmodel=nerfmodel,
        rgbfunction=opt.rgbfunction,
        pipeline=opt.rdpip,
        points=points,
        colors=features_dc,
        time_duration=opt.time_duration,
        deformation_method=opt.deformation_method,
        initialize=True,
        sh_levels=3,
        sh_channels=sh_channels,
        sh_warmup=sh_warmup,
        learnable_positions=True,
        triangle_scale=1,
        freeze_gaussians=False,
        surface_mesh_to_bind=o3d_mesh,
        surface_mesh_thickness=None,
        learn_surface_mesh_positions=True,
        learn_surface_mesh_opacity=True,
        learn_surface_mesh_scales=True,
        n_gaussians_per_surface_triangle=1,
    )

    if hexplane:
        xyz_max = nerfmodel.pcd.points.max(axis=0)
        xyz_min = nerfmodel.pcd.points.min(axis=0)
        sugar.dy_gs_predictor.deformation.deformation_net.set_aabb(xyz_max, xyz_min)

    CONSOLE.print(f'\nSuGaR model has been initialized.')
    CONSOLE.print(f'Checkpoints will be saved in {sugar_checkpoint_path}')

    torch.cuda.empty_cache()

    # ====================Initialize optimizer====================
    opt_params = OptimizationParams(dyoptimizationparams)

    cameras_spatial_extent = sugar.get_cameras_spatial_extent()
    # optimizer = NeuralGaussianOptimizer(sugar, opt_params, spatial_lr_scale=cameras_spatial_extent)
    optimizer = PNDGaussianOptimizer(sugar, opt_params, spatial_lr_scale=cameras_spatial_extent)
    CONSOLE.print("Optimizer initialized.")

    # ====================Initialize densifier====================
    gaussian_densifier = SD_MSDensifier(
        sugar_model=sugar,
        sugar_optimizer=optimizer,
        grad_threshold=densify_grad_threshold,
        min_opacity=prune_opacity_threshold,
        max_screen_size=20,
        scene_extent=cameras_spatial_extent,
        percent_dense=dyoptimizationparams.percent_dense,
        )
    CONSOLE.print("Densifier initialized.")

    # ====================Create dataloader====================
    training_dataset = nerfmodel.train_cam_dataset
    training_dataloader = DataLoader(training_dataset, batch_size=opt.batch_size, shuffle=True, num_workers=4,
                                     collate_fn=lambda x: x, pin_memory=True, drop_last=True)

    # ====================Start training====================
    # logger setup
    # args.logger = 'none'
    if args.logger == 'wandb':
        import wandb
        wandb.init(project="4dgs_sd_sugar")
        logger = wandb
    elif args.logger == 'tb':
        from torch.utils.tensorboard import SummaryWriter
        logger = SummaryWriter(sugar_checkpoint_path)
    else:
        CONSOLE.print("Logger not available: not logging progress")
        logger = None

    sugar.train()

    train_losses = []

    progress = Progress(
        console=CONSOLE
    )
    progress_task = progress.add_task(description="Training", total=num_iterations)
    progress.start()

    best_psnr = 0.0
    best_avg_psnr = 0.0
    iteration = 0

    render_canonical = True
    pred_st_color = False
    pos_delta = None

    # mask_blur = torch.zeros(sugar.n_st_points + sugar.n_dy_points, device='cuda')
    size_thre = nerfmodel.image_height * nerfmodel.image_width / 5000

    for epoch in range(9_999_999):
        # batch training
        if iteration >= 2000 and epoch % 2 == 0:
            gaussian_densifier.importance_prune(factor=1.0)
            gaussian_densifier.mask_blur_st = torch.zeros(sugar.n_st_points, device='cuda')
            gaussian_densifier.mask_blur_dy = torch.zeros(sugar.n_dy_points, device='cuda')
        gaussian_densifier.reinit_importance()
        for batch_idx, data in enumerate(training_dataloader):
            iteration += 1

            if iteration == 801:
                render_canonical = False
                # pred_st_color = True
                # torch.cuda.empty_cache()

            if iteration == 3000:
                dynamic_mask_regularization = False

            # Update learning rates
            optimizer.update_learning_rate(iteration)

            # Every 1000 its we increase the levels of SH up to a maximum degree
            if not initialize_from_trained_3dgs and (iteration % dyoptimizationparams.sh_increase_interval == 0):
                sugar.oneupSHdegree()

            batch_point_grad, batch_visibility_filter, batch_radii = [], [], []
            batch_dy_point_grad, batch_dy_visibility_filter, batch_dy_radii = [], [], []

            # We iterate per image in batch
            for i in range(opt.batch_size):
                gt_image, gs_camera, p3d_camera = data[i]
                gt_image = gt_image.cuda()
                gs_camera = gs_camera.cuda()
                p3d_camera = p3d_camera.cuda()

                # render_image_3d_gaussian_rasterizer
                outputs = sugar.render_image_mini_splatting(
                    nerf_camera=gs_camera,
                    p3d_camera=p3d_camera,
                    time_idx=None,
                    iteration=iteration,
                    verbose=False,
                    bg_color_channel=None,
                    pred_st_color=pred_st_color,
                    render_canonical=render_canonical,
                    render_static_only=False,
                    render_dynamic_only=False,
                    return_2d_radii=True,
                    return_opacities=enforce_entropy_regularization,
                    return_dynamic_gs=not render_canonical,
                )

                pred_rgb = outputs['image']
                radii = outputs['radii']
                visibility_filter = outputs['visibility_filter']
                viewspace_points = outputs['viewspace_points']

                n_st_points = sugar.n_st_points
                # split blur guassian from mini-splatting
                area_max = outputs["area_max"]
                # mask_blur = torch.logical_or(mask_blur, area_max > (pred_rgb.shape[1] * pred_rgb.shape[2] / 5000))
                gaussian_densifier.mask_blur_st = torch.logical_or(gaussian_densifier.mask_blur_st, area_max[:n_st_points] > size_thre)
                gaussian_densifier.mask_blur_dy = torch.logical_or(gaussian_densifier.mask_blur_dy, area_max[n_st_points:] > size_thre)

                # compute importance score
                accum_weights = outputs["accum_weights"]
                area_proj = outputs["area_proj"]
                gaussian_densifier.accum_area_max_st = gaussian_densifier.accum_area_max_st + area_max[:n_st_points]
                gaussian_densifier.accum_area_max_dy = gaussian_densifier.accum_area_max_dy + area_max[n_st_points:]
                gaussian_densifier.imp_score_st = gaussian_densifier.imp_score_st + accum_weights[:n_st_points]
                gaussian_densifier.imp_score_dy = gaussian_densifier.imp_score_dy + accum_weights[n_st_points:]
                gaussian_densifier.imp_score_st[gaussian_densifier.accum_area_max_st == 0] = 0
                gaussian_densifier.imp_score_dy[gaussian_densifier.accum_area_max_dy == 0] = 0

                # Compute loss
                L1 = l1_loss(pred_rgb, gt_image)
                Lssim = 1.0 - ssim(pred_rgb, gt_image)
                loss = (1.0 - dyoptimizationparams.lambda_dssim) * L1 + dyoptimizationparams.lambda_dssim * Lssim

                # dynamic loss
                mask = gs_camera.dynamic_mask
                mask = mask.unsqueeze(0).repeat(3, 1, 1)
                dyL1 = l1_loss_mask(pred_rgb * mask, gt_image * mask, mask)
                loss = loss + dyL1

                # loss dict used for logger
                losses = {'L1': L1.item(), 'Lssim': Lssim.item(), 'Lrgb': loss.item(), 'dyL1': dyL1.item()}

                # regularize hexplane
                if hexplane and not render_canonical:
                    tv_loss = sugar.dy_gs_predictor.deformation.compute_regulation(plane_tv_weight=0.0002, time_smoothness_weight=0.001, l1_time_planes_weight=0.0001)
                    losses['Ltv'] = tv_loss
                    loss = loss + tv_loss

                # regularize transmittance work with progressive_decrease_opacity()
                if densify_from_iter < iteration < densify_until_iter:
                    residual_transmittance = 1.0 - outputs['alpha']
                    Ltransmittance = 0.1 * residual_transmittance.mean()
                    losses['Ltransmittance'] = Ltransmittance
                    loss = loss + Ltransmittance

                if enforce_entropy_regularization and start_entropy_regularization_from < iteration < end_entropy_regularization_at:
                    if iteration == start_entropy_regularization_from + 1:
                        CONSOLE.print("[INFO] Starting entropy regularization.")
                    st_visibility_filter = visibility_filter[:sugar.n_st_points]
                    vis_opacities = sugar.strengths[st_visibility_filter]
                    Lentropy = entropy_regularization_factor * (
                            - vis_opacities * torch.log(vis_opacities + 1e-10)
                            - (1 - vis_opacities) * torch.log(1 - vis_opacities + 1e-10)).mean()
                    losses['Lentropy'] = Lentropy
                    loss = loss + Lentropy

                # gaussian scales regularization
                if iteration > 1500:
                    # size_mask = sugar.dy_scaling.max(dim=1).values > 0.1 * cameras_spatial_extent
                    # if size_mask.sum() > 0:
                    #     dy_scale = 0.1 * (sugar.dy_scaling[size_mask].max(dim=1).values - 0.1 * cameras_spatial_extent).mean()
                    #     losses['Lscale'] = dy_scale
                    #     loss = loss + dy_scale
                    size_mask = outputs['dy_scales'].max(dim=1).values > 0.12 * cameras_spatial_extent
                    if size_mask.sum() > 0:
                        dy_scale = 0.1 * (outputs['dy_scales'][size_mask].max(dim=1).values - 0.12 * cameras_spatial_extent).mean()
                        losses['Lscale'] = dy_scale
                        loss = loss + dy_scale

                    st_size_mask = sugar.scaling.max(dim=1).values > 0.1 * cameras_spatial_extent
                    if st_size_mask.sum() > 0:
                        st_scale = 0.1 * (sugar.scaling[st_size_mask].max(dim=1).values - 0.1 * cameras_spatial_extent).mean()
                        if 'Lscale' not in losses.keys():
                            losses['Lscale'] = st_scale
                        else:
                            losses['Lscale'] += st_scale
                        loss = loss + st_scale

                # let dynamic area to 0 in static gaussian
                if dynamic_mask_regularization and (iteration < 200):
                    st_render = sugar.render_image_mini_splatting(
                        nerf_camera=gs_camera,
                        p3d_camera=p3d_camera,
                        time_idx=None,
                        iteration=iteration,
                        render_static_only=True,
                        bg_color_channel=None,
                        render_canonical=render_canonical,
                        return_opacities=True,
                    )
                    st_rgb = st_render['image']
                    st_dy_rgb = st_rgb * mask
                    Lst = torch.sum(st_dy_rgb) / torch.sum(mask)
                    losses['Ldy_st'] = Lst
                    loss = loss + Lst

                # let static area to 0 in dynamic gaussian
                if dynamic_mask_regularization and ((200 < iteration < 800) or (iteration % 1000 > 900)):
                    dy_render = sugar.render_image_mini_splatting(
                        nerf_camera=gs_camera,
                        p3d_camera=p3d_camera,
                        time_idx=None,
                        iteration=iteration,
                        render_dynamic_only=True,
                        bg_color_channel=None,
                        render_canonical=render_canonical,
                        return_opacities=True,
                    )
                    dy_rgb = dy_render['image']
                    dy_st_rgb = dy_rgb * ~mask
                    Ldy = torch.sum(dy_st_rgb) / torch.sum(~mask)
                    losses['Ldy_st'] = Ldy
                    loss = loss + Ldy

                # if iteration > 3000 and (iteration % 1000 > 900):
                #     st_render = sugar.render_image_3d_gaussian_rasterizer(
                #         nerf_camera=gs_camera,
                #         p3d_camera=p3d_camera,
                #         time_idx=time_idx_dict[gs_camera.timestamp],
                #         iteration=iteration,
                #         render_static_only=True,
                #         bg_color_channel=None,
                #         render_canonical=render_canonical,
                #         return_opacities=True,
                #     )
                #     st_rgb = st_render['image']
                #     st_st_rgb = st_rgb * ~mask
                #     Lstst = l1_loss_mask(st_st_rgb * ~mask, gt_image * ~mask, ~mask)
                #     losses['Lstst'] = Lstst
                #     loss = loss + Lstst

                # normal regularization
                if normal_regularization and (iteration > start_normal_regularization_from):
                    rend_normal = outputs['normal']
                    surf_normal = outputs['surf_normal']
                    normal_error = (1 - (rend_normal * surf_normal).sum(dim=0))[None]
                    normal_loss = dyoptimizationparams.lambda_normal * normal_error.mean()
                    losses['Lnormal'] = normal_loss
                    loss += normal_loss

                # depth distortion regularization
                if dist_regularization and (iteration > start_depth_distortion_regularization_from):
                    rend_dist = outputs["dist"]
                    dist_loss = dyoptimizationparams.lambda_dist * rend_dist.mean()
                    losses['Ldist'] = dist_loss
                    loss += dist_loss

                # Update parameters
                loss = loss / opt.batch_size
                loss.backward()
                losses['loss'] = loss.item()

                # batch dict used for densification
                if opt.batch_size > 1:
                    points_grad = viewspace_points.grad[:sugar.n_st_points]
                    batch_point_grad.append(torch.norm(points_grad[:, :2], dim=-1))
                    batch_radii.append(radii[:sugar.n_st_points:])
                    batch_visibility_filter.append(visibility_filter[:sugar.n_st_points])

                    dy_points_grad = viewspace_points.grad[sugar.n_st_points:]
                    batch_dy_point_grad.append(torch.norm(dy_points_grad[:, :2], dim=-1))
                    batch_dy_radii.append(radii[sugar.n_st_points:])
                    batch_dy_visibility_filter.append(visibility_filter[sugar.n_st_points:])

            if opt.batch_size > 1:
                # compute batch grad
                visibility_count = torch.stack(batch_visibility_filter, 1).sum(1)
                visibility_filter = visibility_count > 0

                radii = torch.stack(batch_radii, 1).max(1)[0]

                batch_viewspace_point_grad = torch.stack(batch_point_grad, 1).sum(1)
                batch_viewspace_point_grad[visibility_filter] = batch_viewspace_point_grad[visibility_filter] * opt.batch_size / visibility_count[visibility_filter]
                batch_viewspace_point_grad = batch_viewspace_point_grad.unsqueeze(1)

                dy_visibility_count = torch.stack(batch_dy_visibility_filter, 1).sum(1)
                dy_visibility_filter = dy_visibility_count > 0

                dy_radii = torch.stack(batch_dy_radii, 1).max(1)[0]

                batch_viewspace_dy_point_grad = torch.stack(batch_dy_point_grad, 1).sum(1)
                batch_viewspace_dy_point_grad[dy_visibility_filter] = batch_viewspace_dy_point_grad[dy_visibility_filter] * opt.batch_size / dy_visibility_count[dy_visibility_filter]
                batch_viewspace_dy_point_grad = batch_viewspace_dy_point_grad.unsqueeze(1)

            with torch.no_grad():
                # logger
                test_psnr, avg_psnr = logger_eval(args.logger, logger, iteration, losses, None, save_milestones,
                                                  training_dataset, nerfmodel.test_cam_dataset, sugar, sugar.render_image_mini_splatting,
                                                  render_canonical=render_canonical, pred_st_color=pred_st_color)

                # Print loss
                train_losses.append(loss.detach().item())
                # if iteration % 2 == 0:
                progress.update(progress_task, advance=1, description=f"Iteration={iteration}, loss: {loss.item():>6f}, l1: {L1.item():>6f}, Lssim: {Lssim.item():>6f}")

                # Save model
                if iteration in save_milestones:
                    if test_psnr >= best_psnr:
                        best_psnr = test_psnr
                        CONSOLE.print("[ITER {}] Saving best checkpoint".format(iteration))
                        model_path = os.path.join(sugar_checkpoint_path, f'best.pt')
                        sugar.save_model(path=model_path, iteration=iteration)
                    else:
                        if avg_psnr >= best_avg_psnr:
                            best_avg_psnr = avg_psnr
                            CONSOLE.print("[ITER {}] Saving best avg checkpoint".format(iteration))
                            model_path = os.path.join(sugar_checkpoint_path, f'best_avg.pt')
                            sugar.save_model(path=model_path, iteration=iteration)

                if iteration in save_iteration:
                    model_path = os.path.join(sugar_checkpoint_path, f'iteration_{iteration}.pt')
                    sugar.save_model(path=model_path, iteration=iteration, optimizer_state_dict=optimizer.state_dict())

            # Densification
            with torch.no_grad():
                if iteration < densify_until_iter:
                    if opt.batch_size == 1:
                        gaussian_densifier.update_densification_stats(viewspace_points, radii[:sugar.n_st_points], visibility_filter[:sugar.n_st_points])
                        gaussian_densifier.update_dy_densification_stats(viewspace_points, radii[sugar.n_st_points:],
                                                                         visibility_filter[sugar.n_st_points:])
                    else:
                        gaussian_densifier.max_radii2D[visibility_filter] = torch.max(gaussian_densifier.max_radii2D[visibility_filter],
                                                                                      radii[visibility_filter])
                        gaussian_densifier.update_densification_stats_grad(batch_viewspace_point_grad, visibility_filter)

                        gaussian_densifier.dy_max_radii2D[dy_visibility_filter] = torch.max(gaussian_densifier.dy_max_radii2D[dy_visibility_filter],
                                                                                      dy_radii[dy_visibility_filter])
                        gaussian_densifier.update_dy_densification_stats_grad(batch_viewspace_dy_point_grad, dy_visibility_filter)

                    # prune static points in dynamic gaussian set
                    # if iteration > 3000 and (iteration % 100 == 0):
                    #     # dxyz_mean = torch.mean(stacked, dim=0)
                    #     dxyz_mean = torch.max(pos_delta, dim=1)[0]
                    #     static_mask = (dxyz_mean < 0.05).squeeze()
                    #     gaussian_densifier.prune_dy_points(static_mask)
                    #     pos_delta = None
                    # If K nearest points are static, prune the dynamic point
                    if not render_canonical and (iteration - 50) % 500 == 0:
                        knns = knn_points(outputs['dy_points'][None], outputs['all_points'][None], K=16)
                        knn_idx = knns.idx[0]
                        mask = (knn_idx < sugar.n_st_points).all(dim=-1)
                        if mask.any():
                            gaussian_densifier.prune_dy_points(mask)

                    if iteration > densify_from_iter and iteration % densification_interval == 0:
                        # size_threshold = 20 if iteration > opacity_reset_interval else None
                        gaussian_densifier.densify_and_prune(densify_grad_threshold, prune_opacity_threshold,
                                                             cameras_spatial_extent)

                        # n_points = sugar.n_st_points + sugar.n_dy_points
                        gaussian_densifier.mask_blur_st = torch.zeros(sugar.n_st_points, device='cuda')
                        gaussian_densifier.mask_blur_dy = torch.zeros(sugar.n_dy_points, device='cuda')

                        # imp_score = torch.zeros(n_points).cuda()
                        # accum_area_max = torch.zeros(n_points).cuda()

                        gaussian_densifier.progressive_decrease_opacity()
                        gaussian_densifier.progressive_decrease_dy_opacity()

                    # selected_frames = []
                    # if iteration > 3000 and iteration % 100 == 0:
                    #     n_points = sugar.n_st_points + sugar.n_dy_points
                    #     imp_score = torch.zeros(n_points).cuda()
                    #     accum_area_max = torch.zeros(n_points).cuda()
                    #
                    #     selected_times = random.sample(timestamps, 2)
                    #     selected_frames.append(nerfmodel.train_time_gs_cameras[timestamp] for timestamp in selected_times)
                    #     for viewport in selected_frames:
                    #         outputs = sugar.render_image_mini_splatting(
                    #             nerf_camera=viewport.cuda(),
                    #             p3d_camera=None,
                    #             time_idx=None,
                    #             iteration=iteration,
                    #             verbose=False,
                    #             bg_color_channel=None,
                    #             render_canonical=render_canonical,
                    #             pred_st_color=pred_st_color,
                    #             render_static_only=False,
                    #             render_dynamic_only=False,
                    #             return_2d_radii=False,
                    #             return_opacities=True,
                    #         )
                    #         accum_weights = outputs["accum_weights"]
                    #         area_proj = outputs["area_proj"]
                    #         area_max = outputs["area_max"]
                    #         accum_area_max = accum_area_max + area_max
                    #         imp_score = imp_score + accum_weights
                    #         imp_score[accum_area_max == 0] = 0
                    #         prob = imp_score / imp_score.sum()
                    #         prob = prob.cpu().numpy()
                    #
                    #     factor = 0.1
                    #     num_sampled = int(n_points * factor * ((prob != 0).sum() / prob.shape[0]))
                    #     indices = np.random.choice(n_points, size=num_sampled, p=prob, replace=False)
                    #     mask = np.zeros(n_points, dtype=bool)
                    #     mask[indices] = True
                    #     gaussian_densifier.prune_st_points(mask[:sugar.n_st_points]==False)
                    #     gaussian_densifier.prune_dy_points(mask[sugar.n_st_points:]==False)

                # Prune low-opacity gaussians for optimizing triangles
                if iteration in prune_low_opacity_gaussians_interval:
                    prune_mask = gaussian_densifier.prune_st_opacity(prune_hard_opacity_threshold)
                    gaussian_densifier.prune_st_points(prune_mask)
                    prune_mask = gaussian_densifier.prune_dy_opacity(prune_hard_opacity_threshold)
                    gaussian_densifier.prune_dy_points(prune_mask)
                    CONSOLE.print(f'[INFO] Pruning finished: {sugar.n_st_points} st and {sugar.n_dy_points} dy gaussians left ')

                    torch.cuda.empty_cache()

            # Optimization step
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            if iteration >= num_iterations:
                progress.stop()
                sys.exit(0)


def sd_decouple_sugar_trainer_30(args):
    # ====================Parameters====================
    opt = args.opt

    # Regularization
    dynamic_mask_regularization = True
    hexplane = True if opt.deformation_method == 'hex' else False
    enforce_entropy_regularization = True
    if enforce_entropy_regularization:
        start_entropy_regularization_from = 7000  # 7000
        end_entropy_regularization_at = 15_000  # 9000
        entropy_regularization_factor = 0.1

    regularize_sdf = True
    if regularize_sdf:
        beta_mode = 'average'  # 'learnable', 'average' or 'weighted_average'

        start_sdf_regularization_from = start_entropy_regularization_from + 2000  # 9000

        use_sdf_estimation_loss = True
        enforce_samples_to_be_on_surface = False
        if use_sdf_estimation_loss or enforce_samples_to_be_on_surface:
            sdf_estimation_mode = 'sdf'  # 'sdf' or 'density'
            # sdf_estimation_factor = 0.2  # 0.1 or 0.2?
            samples_on_surface_factor = 0.2  # 0.05

            squared_sdf_estimation_loss = False
            squared_samples_on_surface_loss = False

            normalize_by_sdf_std = False

            start_sdf_estimation_from = start_sdf_regularization_from

            sample_only_in_gaussians_close_to_surface = True
            close_gaussian_threshold = 2.  # 2.

            backpropagate_gradients_through_depth = True  # True

        density_factor = 1. / 16.  # Should be equal to 1. / regularity_knn
        if (use_sdf_estimation_loss or enforce_samples_to_be_on_surface) and sdf_estimation_mode == 'density':
            density_factor = 1.

        use_sdf_better_normal_loss = True
        if use_sdf_better_normal_loss:
            start_sdf_better_normal_from = start_sdf_regularization_from
            # sdf_better_normal_factor = 0.2  # 0.1 or 0.2?
            sdf_better_normal_gradient_through_normal_only = True

        density_threshold = 1.  # 0.5 * density_factor
        n_samples_for_sdf_regularization = 300_000  # 300_000  1_000_000
        sdf_sampling_scale_factor = 1.5
        sdf_sampling_proportional_to_volume = False
    else:
        beta_mode = None

    if regularize_sdf:
        regularize = True
        regularity_knn = 16  # 16
        regularity_samples = -1  # Retry with 1000, 10000
        reset_neighbors_every = 500  # 500 until now
        regularize_from = start_sdf_regularization_from  # 0 until now
        start_reset_neighbors_from = regularize_from + 1  # 0 until now (should be equal to regularize_from + 1?)
    else:
        regularize = False
        regularity_knn = 0

    # not bind_to_surface_mesh in this stage
    o3d_mesh = None

    # Opacity management
    prune_low_opacity_gaussians_interval = 3000  # [6000, 7000, 9_000]
    prune_hard_opacity_threshold = 0.5

    # parameters from config file
    sdf_estimation_factor = args.estimation_factor
    sdf_better_normal_factor = args.normal_factor
    dymodelparams = args.DyModelParams
    dyoptimizationparams = args.DyOptimizationParams
    dypipelineparams = args.DyPipelineParams

    #
    num_iterations = dyoptimizationparams.iterations
    if enforce_entropy_regularization:
        end_entropy_regularization_at = num_iterations
    # -----Log and save-----
    save_milestones = [i for i in range(0, num_iterations+1, 500)]
    save_iteration = [7000, 9000]

    # Densifier and pruning
    densify_from_iter = dyoptimizationparams.densify_from_iter  # 100
    densify_until_iter = dyoptimizationparams.densify_until_iter  # 15_000

    densification_interval = dyoptimizationparams.densification_interval  # 100
    opacity_reset_interval = dyoptimizationparams.opacity_reset_interval  # 3000
    densify_grad_threshold = dyoptimizationparams.densify_grad_threshold  # 0.0002
    prune_opacity_threshold = dyoptimizationparams.thresh_opa_prune  # 0.005
    # ====================End of parameters====================

    opt.output_dir = os.path.join(opt.output_dir, "sd_gs", opt.model_path.split("/")[-1])

    # Creates save directory if it does not exist
    sugar_checkpoint_path = f'estimXX_sdfnormYY_30'.replace(
        'XX', str(sdf_estimation_factor).replace('.', '')
    ).replace('YY', str(sdf_better_normal_factor).replace('.', ''))
    os.makedirs(opt.output_dir, exist_ok=True)
    sugar_checkpoint_path = create_dir(opt.output_dir, sugar_checkpoint_path)
    os.makedirs(sugar_checkpoint_path, exist_ok=True)

    CONSOLE.print("-----Parsed parameters-----")
    CONSOLE.print("Source path:", )
    CONSOLE.print("Gaussian Splatting checkpoint path:", opt.model_path)
    CONSOLE.print("SUGAR checkpoint path:", sugar_checkpoint_path)
    CONSOLE.print("---------------------------")

    # ====================Load NeRF model and training data====================
    # -----Model parameters-----
    initialize_from_trained_3dgs = not dymodelparams.init_from_pcd
    sh_warmup = dymodelparams.init_from_pcd

    # Load dataset and 4dsh gaussian model
    CONSOLE.print(f"\nLoading config {opt.model_path}...")
    nerfmodel = FourDSHGaussianSplattingWrapper(
        source_path=opt.source_path,
        output_path=opt.model_path,
        pipeline=opt.rdpip,
        model_params=dymodelparams,
        pipeline_params=dypipelineparams,
        opt_params=dyoptimizationparams,
        time_ordered=False,
        duration=opt.time_duration,
        rot_4d=opt.rot_4d,
        force_sh_3d=opt.force_sh_3d,
        num_pts=opt.num_pts,
        num_pts_ratio=opt.num_pts_ratio,
        )
    # time_idx_dict = {value: idx for idx, value in enumerate(timestamps)}
    CONSOLE.print(f'{len(nerfmodel.train_cam_dataset)} training images detected.')

    CONSOLE.print(f'\n Camera resolution scaled to '
          f'{nerfmodel.image_height} x {nerfmodel.image_width}'
    )

    if args.exp_name is not None:
        checkpoint_path = os.path.join(opt.output_dir, args.exp_name, f'iteration_{args.iteration_to_load}.pt')
        assert os.path.exists(checkpoint_path), f"the checkpoint not found in {checkpoint_path}"
        CONSOLE.print(f"loaded checkpoint from {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location='cuda')
        state_dict = checkpoint['state_dict']
        pre_iteration = checkpoint['iteration']
        optimizer_state = checkpoint['optimizer_state_dict']
        points = state_dict['_points'].float().cuda()
        dy_points = state_dict['_dy_points'].float().cuda()
        features_dc = SH2RGB(state_dict['_features_dc'].squeeze(dim=1)).float()
        dy_colors = SH2RGB(state_dict['_dy_features_dc'].squeeze(dim=1)).float()
    else:
        CONSOLE.print("Initializing model from colmap point cloud")
        points = torch.tensor(np.asarray(nerfmodel.pcd.points)).float().cuda()
        features_dc = torch.tensor(np.asarray(nerfmodel.pcd.colors)).float()
        dy_points = None
        dy_colors = None

    # ====================Initialize SuGaR model====================
    # Construct SuGaR model
    sugar = SD_polymlp(
        nerfmodel=nerfmodel,
        rgbfunction=opt.rgbfunction,
        pipeline=opt.rdpip,
        points=points,
        colors=features_dc,
        time_duration=opt.time_duration,
        deformation_method=opt.deformation_method,
        dy_colors=dy_colors,
        dy_points=dy_points,
        initialize=True,
        sh_levels=3,
        learnable_positions=True,
        triangle_scale=1,
        keep_track_of_knn=regularize,
        knn_to_track=regularity_knn,
        freeze_gaussians=False,
        surface_mesh_to_bind=o3d_mesh,
        surface_mesh_thickness=None,
        learn_surface_mesh_positions=True,
        learn_surface_mesh_opacity=True,
        learn_surface_mesh_scales=True,
        n_gaussians_per_surface_triangle=1,
    )

    if hexplane:
        xyz_max = nerfmodel.pcd.points.max(axis=0)
        xyz_min = nerfmodel.pcd.points.min(axis=0)
        sugar.dy_gs_predictor.deformation.deformation_net.set_aabb(xyz_max, xyz_min)

    if args.exp_name is not None:
        sugar.load_state_dict(state_dict, strict=True)
        sugar.active_sh_level = 3

    CONSOLE.print(f'\nSuGaR model has been initialized.')
    CONSOLE.print(f'Checkpoints will be saved in {sugar_checkpoint_path}')

    torch.cuda.empty_cache()

    # ====================Initialize optimizer====================
    opt_params = OptimizationParams(dyoptimizationparams)

    cameras_spatial_extent = sugar.get_cameras_spatial_extent()
    optimizer = PNDGaussianOptimizer(sugar, opt_params, spatial_lr_scale=cameras_spatial_extent)
    if args.exp_name is not None:
        optimizer.load_state_dict(optimizer_state)
    CONSOLE.print("Optimizer initialized.")

    # ====================Initialize densifier====================
    gaussian_densifier = SD_PolyDensifier(
        sugar_model=sugar,
        sugar_optimizer=optimizer,
        grad_threshold=densify_grad_threshold,
        min_opacity=prune_opacity_threshold,
        max_screen_size=20,
        scene_extent=cameras_spatial_extent,
        percent_dense=dyoptimizationparams.percent_dense,
        )
    CONSOLE.print("Densifier initialized.")

    # ====================Create dataloader====================
    training_dataset = nerfmodel.train_cam_dataset
    training_dataloader = DataLoader(training_dataset, batch_size=opt.batch_size, shuffle=True, num_workers=4,
                                     collate_fn=lambda x: x, pin_memory=True, drop_last=True)

    # ====================Start training====================
    # logger setup
    # args.logger = 'none'
    if args.logger == 'wandb':
        import wandb
        wandb.init(project="3dgs_sd_sugar")
        logger = wandb
    elif args.logger == 'tb':
        from torch.utils.tensorboard import SummaryWriter
        logger = SummaryWriter(sugar_checkpoint_path)
    else:
        CONSOLE.print("Logger not available: not logging progress")
        logger = None

    sugar.train()

    train_losses = []

    progress = Progress(
        console=CONSOLE
    )
    progress_task = progress.add_task(description="Training", total=num_iterations)
    progress.start()

    best_psnr = 0.0
    best_avg_psnr = 0.0

    iteration = 0
    render_canonical = True
    pred_st_color = False
    if args.exp_name is not None:
        iteration = pre_iteration
        render_canonical = False
        # pred_st_color = True
        dynamic_mask_regularization = False

    for epoch in range(9_999_999):
        # batch training
        for data in training_dataloader:
            iteration += 1

            if iteration == 801:
                render_canonical = False
                # pred_st_color = True
                # torch.cuda.empty_cache()

            if iteration == 3000:
                dynamic_mask_regularization = False

            # Update learning rates
            optimizer.update_learning_rate(iteration)

            # Every 1000 its we increase the levels of SH up to a maximum degree
            if not initialize_from_trained_3dgs and (iteration % dyoptimizationparams.sh_increase_interval == 0):
                sugar.oneupSHdegree()

            batch_point_grad, batch_visibility_filter, batch_radii = [], [], []
            batch_dy_point_grad, batch_dy_visibility_filter, batch_dy_radii = [], [], []

            # We iterate per image in batch
            for i in range(opt.batch_size):
                gt_image, gs_camera, p3d_camera = data[i]
                gt_image = gt_image.cuda()
                gs_camera = gs_camera.cuda()
                p3d_camera = p3d_camera.cuda()

                outputs = sugar.render_image_3d_gaussian_rasterizer(
                    nerf_camera=gs_camera,
                    p3d_camera=p3d_camera,
                    time_idx=None,
                    iteration=iteration,
                    verbose=False,
                    bg_color_channel=None,
                    pred_st_color=pred_st_color,
                    render_canonical=render_canonical,
                    render_static_only=False,
                    render_dynamic_only=False,
                    return_2d_radii=True,
                    return_opacities=enforce_entropy_regularization,
                    return_dynamic_gs=not render_canonical,
                )

                pred_rgb = outputs['image']
                radii = outputs['radii']
                visibility_filter = outputs['visibility_filter']
                viewspace_points = outputs['viewspace_points']

                # Compute loss
                L1 = l1_loss(pred_rgb, gt_image)
                Lssim = 1.0 - ssim(pred_rgb, gt_image)
                loss = (1.0 - dyoptimizationparams.lambda_dssim) * L1 + dyoptimizationparams.lambda_dssim * Lssim

                # dynamic loss
                mask = gs_camera.dynamic_mask
                mask = mask.unsqueeze(0).repeat(3, 1, 1)
                dyL1 = l1_loss_mask(pred_rgb * mask, gt_image * mask, mask)
                loss = loss + dyL1

                # loss dict used for logger
                losses = {'L1': L1.item(), 'Lssim': Lssim.item(), 'Lrgb': loss.item(), 'dyL1': dyL1.item()}

                # regularize hexplane
                if hexplane and not render_canonical:
                    tv_loss = sugar.dy_gs_predictor.deformation.compute_regulation(plane_tv_weight=0.0002, time_smoothness_weight=0.001, l1_time_planes_weight=0.0001)
                    losses['Ltv'] = tv_loss
                    loss = loss + tv_loss

                # regularize transmittance work with progressive_decrease_opacity()
                if densify_from_iter < iteration < densify_until_iter:
                    residual_transmittance = 1.0 - outputs['alpha']
                    Ltransmittance = 0.1 * residual_transmittance.mean()
                    losses['Ltransmittance'] = Ltransmittance
                    loss = loss + Ltransmittance

                if enforce_entropy_regularization and start_entropy_regularization_from < iteration < end_entropy_regularization_at:
                    if iteration == start_entropy_regularization_from + 1:
                        CONSOLE.print("[INFO] Starting entropy regularization.")
                    st_visibility_filter = visibility_filter[:sugar.n_st_points]
                    vis_opacities = sugar.strengths[st_visibility_filter]
                    Lentropy = entropy_regularization_factor * (
                            - vis_opacities * torch.log(vis_opacities + 1e-10)
                            - (1 - vis_opacities) * torch.log(1 - vis_opacities + 1e-10)).mean()
                    losses['Lentropy'] = Lentropy
                    loss = loss + Lentropy

                if iteration > 1500:
                    # size_mask = sugar.dy_scaling.max(dim=1).values > 0.1 * cameras_spatial_extent
                    # if size_mask.sum() > 0:
                    #     dy_scale = 0.1 * (sugar.dy_scaling[size_mask].max(dim=1).values - 0.1 * cameras_spatial_extent).mean()
                    #     losses['Lscale'] = dy_scale
                    #     loss = loss + dy_scale
                    size_mask = outputs['dy_scales'].max(dim=1).values > 0.1 * cameras_spatial_extent
                    if size_mask.sum() > 0:
                        dy_scale = 0.1 * (outputs['dy_scales'][size_mask].max(dim=1).values - 0.1 * cameras_spatial_extent).mean()
                        losses['Lscale'] = dy_scale
                        loss = loss + dy_scale

                    st_size_mask = sugar.scaling.max(dim=1).values > 0.1 * cameras_spatial_extent
                    if st_size_mask.sum() > 0:
                        st_scale = 0.1 * (sugar.scaling[st_size_mask].max(dim=1).values - 0.1 * cameras_spatial_extent).mean()
                        if 'Lscale' not in losses.keys():
                            losses['Lscale'] = st_scale
                        else:
                            losses['Lscale'] += st_scale
                        loss = loss + st_scale

                # let dynamic area to 0 in static gaussian
                if dynamic_mask_regularization and (iteration < 200):
                    st_render = sugar.render_image_3d_gaussian_rasterizer(
                        nerf_camera=gs_camera,
                        p3d_camera=p3d_camera,
                        time_idx=None,
                        iteration=iteration,
                        render_static_only=True,
                        bg_color_channel=None,
                        render_canonical=render_canonical,
                        return_opacities=True,
                    )
                    st_rgb = st_render['image']
                    st_dy_rgb = st_rgb * mask
                    Lst = torch.sum(st_dy_rgb) / torch.sum(mask)
                    losses['Ldy_st'] = Lst
                    loss = loss + Lst

                # let static area to 0 in dynamic gaussian
                if dynamic_mask_regularization and ((200 < iteration < 800) or (iteration % 1000 > 900)):
                    dy_render = sugar.render_image_3d_gaussian_rasterizer(
                        nerf_camera=gs_camera,
                        p3d_camera=p3d_camera,
                        time_idx=None,
                        iteration=iteration,
                        render_dynamic_only=True,
                        bg_color_channel=None,
                        render_canonical=render_canonical,
                        return_opacities=True,
                    )
                    dy_rgb = dy_render['image']
                    dy_st_rgb = dy_rgb * ~mask
                    Ldy = torch.sum(dy_st_rgb) / torch.sum(~mask)
                    losses['Ldy_st'] = Ldy
                    loss = loss + Ldy

                if iteration > 3000 and (iteration % 1000 > 900):
                    st_render = sugar.render_image_3d_gaussian_rasterizer(
                        nerf_camera=gs_camera,
                        p3d_camera=p3d_camera,
                        time_idx=None,
                        iteration=iteration,
                        render_static_only=True,
                        bg_color_channel=None,
                        render_canonical=render_canonical,
                        return_opacities=True,
                    )
                    st_rgb = st_render['image']
                    st_st_rgb = st_rgb * ~mask
                    Lstst = l1_loss_mask(st_st_rgb * ~mask, gt_image * ~mask, ~mask)
                    losses['Lstst'] = Lstst
                    loss = loss + Lstst

                # sdf regularization
                if regularize:
                    if iteration > regularize_from:
                        if (iteration >= start_reset_neighbors_from) and (
                                (iteration == regularize_from + 1) or (iteration % reset_neighbors_every == 0)):
                            sugar.reset_neighbors()

                        if iteration > start_sdf_regularization_from:
                            if iteration == start_sdf_regularization_from + 1:
                                best_psnr = 0.0
                                best_avg_psnr = 0.0
                                CONSOLE.print("[INFO] Starting SDF regularization.")

                            sampling_mask = visibility_filter[:sugar.n_st_points]

                            if (use_sdf_estimation_loss or enforce_samples_to_be_on_surface) and iteration > start_sdf_estimation_from:

                                fov_camera = p3d_camera

                                # Render a depth map using gaussian splatting
                                if backpropagate_gradients_through_depth:
                                    depth = outputs['depth'].transpose(0, 1).transpose(1, 2)
                                    depth = depth[..., 0]
                                else:
                                    with torch.no_grad():
                                        depth = outputs['depth'].transpose(0, 1).transpose(1, 2)
                                        depth = depth[..., 0]

                            # If needed, compute which gaussians are close to the surface in the depth map.
                            # Then, we sample points only in these gaussians.
                            # TODO: Compute projections only for gaussians in visibility filter.
                            # TODO: Is the torch.no_grad() a good idea?
                            if sample_only_in_gaussians_close_to_surface:
                                with torch.no_grad():
                                    gaussian_to_camera = torch.nn.functional.normalize(fov_camera.get_camera_center() - sugar.points, dim=-1)
                                    gaussian_centers_in_camera_space = fov_camera.get_world_to_view_transform().transform_points(sugar.points)

                                    gaussian_centers_z = gaussian_centers_in_camera_space[..., 2] + 0.
                                    gaussian_centers_map_z = sugar.get_points_depth_in_depth_map(fov_camera, depth,
                                                                                                 gaussian_centers_in_camera_space)

                                    gaussian_standard_deviations = (
                                            sugar.scaling * quaternion_apply(quaternion_invert(sugar.quaternions), gaussian_to_camera)
                                    ).norm(dim=-1)

                                    gaussians_close_to_surface = (gaussian_centers_map_z - gaussian_centers_z).abs() < close_gaussian_threshold * gaussian_standard_deviations
                                    sampling_mask = sampling_mask * gaussians_close_to_surface

                            n_gaussians_in_sampling = sampling_mask.sum()
                            if n_gaussians_in_sampling > 0:
                                n_samples = n_samples_for_sdf_regularization
                                if n_samples > sugar.n_st_points:
                                    n_samples = sugar.n_st_points

                                sdf_samples, sdf_gaussian_idx = sugar.sample_points_in_gaussians(
                                    num_samples=n_samples,
                                    sampling_scale_factor=sdf_sampling_scale_factor,  # 1.5
                                    mask=sampling_mask,
                                    probabilities_proportional_to_volume=sdf_sampling_proportional_to_volume,  # False
                                )

                                if use_sdf_estimation_loss or use_sdf_better_normal_loss:  # True
                                    fields = sugar.get_field_values(
                                        sdf_samples, sdf_gaussian_idx,
                                        return_sdf=(use_sdf_estimation_loss or enforce_samples_to_be_on_surface) and (
                                                sdf_estimation_mode == 'sdf') and iteration > start_sdf_estimation_from,
                                        density_threshold=density_threshold,
                                        density_factor=density_factor,
                                        return_sdf_grad=False,
                                        sdf_grad_max_value=10.,
                                        return_closest_gaussian_opacities=use_sdf_better_normal_loss and iteration > start_sdf_better_normal_from,
                                        return_beta=(use_sdf_estimation_loss or enforce_samples_to_be_on_surface) and (
                                                sdf_estimation_mode == 'density') and iteration > start_sdf_estimation_from,
                                    )

                                if (use_sdf_estimation_loss or enforce_samples_to_be_on_surface) and iteration > start_sdf_estimation_from:
                                    # Compute the depth of the points in the gaussians
                                    sdf_samples_in_camera_space = fov_camera.get_world_to_view_transform().transform_points(sdf_samples)
                                    sdf_samples_z = sdf_samples_in_camera_space[..., 2] + 0.
                                    proj_mask = sdf_samples_z > fov_camera.znear
                                    sdf_samples_map_z = sugar.get_points_depth_in_depth_map(fov_camera, depth,
                                                                                            sdf_samples_in_camera_space[proj_mask])
                                    sdf_estimation = sdf_samples_map_z - sdf_samples_z[proj_mask]

                                    if not sample_only_in_gaussians_close_to_surface:  # not False
                                        raise NotImplementedError("Not implemented yet.")

                                    with torch.no_grad():
                                        if normalize_by_sdf_std:
                                            sdf_sample_std = gaussian_standard_deviations[sdf_gaussian_idx][proj_mask]
                                        else:
                                            sdf_sample_std = sugar.get_cameras_spatial_extent() / 10.

                                    if use_sdf_estimation_loss:  # True
                                        if sdf_estimation_mode == 'sdf':
                                            sdf_values = fields['sdf'][proj_mask]
                                            if squared_sdf_estimation_loss:
                                                sdf_estimation_loss = ((sdf_values - sdf_estimation.abs()) / sdf_sample_std).pow(2)
                                            else:
                                                sdf_estimation_loss = (sdf_values - sdf_estimation.abs()).abs() / sdf_sample_std
                                            Lsdf = sdf_estimation_factor * sdf_estimation_loss.clamp(
                                                max=10. * sugar.get_cameras_spatial_extent()).mean()
                                            losses['Lsdf'] = Lsdf
                                            loss = loss + Lsdf
                                        elif sdf_estimation_mode == 'density':
                                            beta = fields['beta'][proj_mask]
                                            densities = fields['density'][proj_mask]
                                            target_densities = torch.exp(-0.5 * sdf_estimation.pow(2) / beta.pow(2))
                                            if squared_sdf_estimation_loss:
                                                sdf_estimation_loss = ((densities - target_densities)).pow(2)
                                            else:
                                                sdf_estimation_loss = (densities - target_densities).abs()
                                            Ldensity = sdf_estimation_factor * sdf_estimation_loss.mean()
                                            losses['Ldensity'] = Ldensity
                                            loss = loss + Ldensity
                                        else:
                                            raise ValueError(f"Unknown sdf_estimation_mode: {sdf_estimation_mode}")

                                    if enforce_samples_to_be_on_surface:  # False
                                        if squared_samples_on_surface_loss:
                                            samples_on_surface_loss = (sdf_estimation / sdf_sample_std).pow(2)
                                        else:
                                            samples_on_surface_loss = sdf_estimation.abs() / sdf_sample_std
                                        Less = samples_on_surface_factor * samples_on_surface_loss.clamp(
                                            max=10. * sugar.get_cameras_spatial_extent()).mean()
                                        losses['Less'] = Less
                                        loss = loss + Less

                                if use_sdf_better_normal_loss and (iteration > start_sdf_better_normal_from):

                                    closest_gaussians_idx = sugar.knn_idx[sdf_gaussian_idx]
                                    # Compute minimum scaling
                                    closest_min_scaling = sugar.scaling.min(dim=-1)[0][closest_gaussians_idx].detach().view(
                                        len(sdf_samples), -1)

                                    # Compute normals and flip their sign if needed
                                    closest_gaussian_normals = sugar.get_normals(estimate_from_points=False)[closest_gaussians_idx]
                                    samples_gaussian_normals = sugar.get_normals(estimate_from_points=False)[sdf_gaussian_idx]
                                    closest_gaussian_normals = closest_gaussian_normals * torch.sign(
                                        (closest_gaussian_normals * samples_gaussian_normals[:, None]).sum(dim=-1, keepdim=True)
                                    ).detach()

                                    # Compute weights for normal regularization, based on the gradient of the sdf
                                    closest_gaussian_opacities = fields[
                                        'closest_gaussian_opacities'].detach()  # Shape is (n_samples, n_neighbors)
                                    normal_weights = ((sdf_samples[:, None] - sugar.points[
                                        closest_gaussians_idx]) * closest_gaussian_normals).sum(
                                        dim=-1).abs()  # Shape is (n_samples, n_neighbors)
                                    if sdf_better_normal_gradient_through_normal_only:
                                        normal_weights = normal_weights.detach()
                                    normal_weights = closest_gaussian_opacities * normal_weights / closest_min_scaling.clamp(
                                        min=1e-6) ** 2  # Shape is (n_samples, n_neighbors)

                                    # The weights should have a sum of 1 because of the eikonal constraint
                                    normal_weights_sum = normal_weights.sum(dim=-1).detach()  # Shape is (n_samples,)
                                    normal_weights = normal_weights / normal_weights_sum.unsqueeze(-1).clamp(
                                        min=1e-6)  # Shape is (n_samples, n_neighbors)

                                    # Compute regularization loss
                                    sdf_better_normal_loss = (
                                            samples_gaussian_normals - (normal_weights[..., None] * closest_gaussian_normals).sum(
                                        dim=-2)
                                    ).pow(2).sum(dim=-1)  # Shape is (n_samples,)
                                    Lsbn = sdf_better_normal_factor * sdf_better_normal_loss.mean()
                                    losses['Lsbn'] = Lsbn
                                    loss = loss + Lsbn
                            else:
                                CONSOLE.log("WARNING: No gaussians available for sampling.")

                # Update parameters
                loss = loss / opt.batch_size
                loss.backward()
                losses['loss'] = loss.item()

                # batch dict used for densification
                if opt.batch_size > 1:
                    points_grad = viewspace_points.grad[:sugar.n_st_points]
                    batch_point_grad.append(torch.norm(points_grad[:, :2], dim=-1))
                    batch_radii.append(radii[:sugar.n_st_points:])
                    batch_visibility_filter.append(visibility_filter[:sugar.n_st_points])

                    dy_points_grad = viewspace_points.grad[sugar.n_st_points:]
                    batch_dy_point_grad.append(torch.norm(dy_points_grad[:, :2], dim=-1))
                    batch_dy_radii.append(radii[sugar.n_st_points:])
                    batch_dy_visibility_filter.append(visibility_filter[sugar.n_st_points:])

            if opt.batch_size > 1:
                # compute batch grad
                visibility_count = torch.stack(batch_visibility_filter, 1).sum(1)
                visibility_filter = visibility_count > 0

                radii = torch.stack(batch_radii, 1).max(1)[0]

                batch_viewspace_point_grad = torch.stack(batch_point_grad, 1).sum(1)
                batch_viewspace_point_grad[visibility_filter] = batch_viewspace_point_grad[visibility_filter] * opt.batch_size / visibility_count[visibility_filter]
                batch_viewspace_point_grad = batch_viewspace_point_grad.unsqueeze(1)

                dy_visibility_count = torch.stack(batch_dy_visibility_filter, 1).sum(1)
                dy_visibility_filter = dy_visibility_count > 0

                dy_radii = torch.stack(batch_dy_radii, 1).max(1)[0]

                batch_viewspace_dy_point_grad = torch.stack(batch_dy_point_grad, 1).sum(1)
                batch_viewspace_dy_point_grad[dy_visibility_filter] = batch_viewspace_dy_point_grad[dy_visibility_filter] * opt.batch_size / dy_visibility_count[dy_visibility_filter]
                batch_viewspace_dy_point_grad = batch_viewspace_dy_point_grad.unsqueeze(1)

            with torch.no_grad():
                # logger
                test_psnr, avg_psnr = logger_eval(args.logger, logger, iteration, losses, None, save_milestones,
                                                  training_dataset, nerfmodel.test_cam_dataset, sugar, sugar.render_image_3d_gaussian_rasterizer,
                                                  render_canonical=render_canonical, pred_st_color=pred_st_color)

                # Print loss
                train_losses.append(loss.detach().item())
                # if iteration % 2 == 0:
                progress.update(progress_task, advance=1, description=f"Iteration={iteration}, loss: {loss.item():>6f}, l1: {L1.item():>6f}, Lssim: {Lssim.item():>6f}")

                # Save model
                if iteration in save_milestones:
                    if test_psnr >= best_psnr:
                        best_psnr = test_psnr
                        CONSOLE.print("[ITER {}] Saving best checkpoint".format(iteration))
                        model_path = os.path.join(sugar_checkpoint_path, f'best.pt')
                        sugar.save_model(path=model_path, iteration=iteration)
                    else:
                        if avg_psnr >= best_avg_psnr:
                            best_avg_psnr = avg_psnr
                            CONSOLE.print("[ITER {}] Saving best avg checkpoint".format(iteration))
                            model_path = os.path.join(sugar_checkpoint_path, f'best_avg.pt')
                            sugar.save_model(path=model_path, iteration=iteration)
                if iteration in save_iteration:
                    model_path = os.path.join(sugar_checkpoint_path, f'iteration_{iteration}.pt')
                    sugar.save_model(path=model_path, iteration=iteration, optimizer_state_dict=optimizer.state_dict())

            # Densification
            with torch.no_grad():
                if iteration < densify_until_iter:
                    if opt.batch_size == 1:
                        gaussian_densifier.update_densification_stats(viewspace_points, radii[:sugar.n_st_points], visibility_filter[:sugar.n_st_points])
                        gaussian_densifier.update_dy_densification_stats(viewspace_points, radii[sugar.n_st_points:],
                                                                         visibility_filter[sugar.n_st_points:])
                    else:
                        gaussian_densifier.max_radii2D[visibility_filter] = torch.max(gaussian_densifier.max_radii2D[visibility_filter],
                                                                                      radii[visibility_filter])
                        gaussian_densifier.update_densification_stats_grad(batch_viewspace_point_grad, visibility_filter)

                        gaussian_densifier.dy_max_radii2D[dy_visibility_filter] = torch.max(gaussian_densifier.dy_max_radii2D[dy_visibility_filter],
                                                                                      dy_radii[dy_visibility_filter])
                        gaussian_densifier.update_dy_densification_stats_grad(batch_viewspace_dy_point_grad, dy_visibility_filter)

                    if iteration > densify_from_iter and iteration % densification_interval == 0:
                        # size_threshold = 20 if iteration > opacity_reset_interval else None
                        gaussian_densifier.densify_and_prune(densify_grad_threshold, prune_opacity_threshold,
                                                             cameras_spatial_extent)

                        gaussian_densifier.progressive_decrease_opacity()
                        gaussian_densifier.progressive_decrease_dy_opacity()

                        if regularize and (iteration > regularize_from) and (iteration >= start_reset_neighbors_from):
                            sugar.reset_neighbors()  # update neighbor

                # Prune low-opacity gaussians for optimizing triangles
                if iteration > 7000 and iteration % prune_low_opacity_gaussians_interval == 0:
                    prune_mask = gaussian_densifier.prune_st_opacity(prune_hard_opacity_threshold)
                    gaussian_densifier.prune_st_points(prune_mask)
                    # prune_mask = gaussian_densifier.prune_dy_opacity(prune_hard_opacity_threshold)
                    # gaussian_densifier.prune_dy_points(prune_mask)
                    CONSOLE.print(f'[INFO] Pruning finished: {sugar.n_st_points} st gaussians left ')

                    if regularize and iteration >= start_reset_neighbors_from:
                        sugar.reset_neighbors()

                    torch.cuda.empty_cache()

            # Optimization step
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            # with torch.no_grad():
            #     sugar._trbf_scale.data = torch.clamp(sugar._trbf_scale.data, min=0.00001)

            if iteration >= num_iterations:
                progress.stop()
                sys.exit(0)


def sd_decouple_sugar_trainer_60_blur_split(args):
    # ====================Parameters====================
    opt = args.opt

    # Regularization
    dynamic_mask_regularization = True
    hexplane = True if opt.deformation_method == 'hex' else False
    enforce_entropy_regularization = True
    if enforce_entropy_regularization:
        start_entropy_regularization_from = 7000  # 7000
        end_entropy_regularization_at = 15_000  # 9000
        entropy_regularization_factor = 0.1

    regularize_sdf = True
    if regularize_sdf:
        beta_mode = 'average'  # 'learnable', 'average' or 'weighted_average'

        start_sdf_regularization_from = start_entropy_regularization_from + 2000  # 9000

        use_sdf_estimation_loss = True
        enforce_samples_to_be_on_surface = False
        if use_sdf_estimation_loss or enforce_samples_to_be_on_surface:
            sdf_estimation_mode = 'sdf'  # 'sdf' or 'density'
            # sdf_estimation_factor = 0.2  # 0.1 or 0.2?
            samples_on_surface_factor = 0.2  # 0.05

            squared_sdf_estimation_loss = False
            squared_samples_on_surface_loss = False

            normalize_by_sdf_std = False

            start_sdf_estimation_from = start_sdf_regularization_from

            sample_only_in_gaussians_close_to_surface = True
            close_gaussian_threshold = 2.  # 2.

            backpropagate_gradients_through_depth = True  # True

        density_factor = 1. / 16.  # Should be equal to 1. / regularity_knn
        if (use_sdf_estimation_loss or enforce_samples_to_be_on_surface) and sdf_estimation_mode == 'density':
            density_factor = 1.

        use_sdf_better_normal_loss = True
        if use_sdf_better_normal_loss:
            start_sdf_better_normal_from = start_sdf_regularization_from
            # sdf_better_normal_factor = 0.2  # 0.1 or 0.2?
            sdf_better_normal_gradient_through_normal_only = True

        density_threshold = 1.  # 0.5 * density_factor
        n_samples_for_sdf_regularization = 300_000  # 300_000  1_000_000
        sdf_sampling_scale_factor = 1.5
        sdf_sampling_proportional_to_volume = False
    else:
        beta_mode = None

    if regularize_sdf:
        regularize = True
        regularity_knn = 16  # 16
        regularity_samples = -1  # Retry with 1000, 10000
        reset_neighbors_every = 500  # 500 until now
        regularize_from = start_sdf_regularization_from  # 0 until now
        start_reset_neighbors_from = regularize_from + 1  # 0 until now (should be equal to regularize_from + 1?)
    else:
        regularize = False
        regularity_knn = 0

    # not bind_to_surface_mesh in this stage
    o3d_mesh = None

    # Opacity management
    prune_low_opacity_gaussians_interval = 3000  # [6000, 7000, 9_000]
    prune_hard_opacity_threshold = 0.5

    # parameters from config file
    sdf_estimation_factor = args.estimation_factor
    sdf_better_normal_factor = args.normal_factor
    dymodelparams = args.DyModelParams
    dyoptimizationparams = args.DyOptimizationParams
    dypipelineparams = args.DyPipelineParams

    #
    num_iterations = dyoptimizationparams.iterations
    if enforce_entropy_regularization:
        end_entropy_regularization_at = num_iterations
    # -----Log and save-----
    save_milestones = [i for i in range(0, num_iterations+1, 500)]
    save_iteration = [7000, 9000]

    # Densifier and pruning
    densify_from_iter = dyoptimizationparams.densify_from_iter  # 100
    densify_until_iter = dyoptimizationparams.densify_until_iter  # 15_000

    densification_interval = dyoptimizationparams.densification_interval  # 100
    opacity_reset_interval = dyoptimizationparams.opacity_reset_interval  # 3000
    densify_grad_threshold = dyoptimizationparams.densify_grad_threshold  # 0.0002
    prune_opacity_threshold = dyoptimizationparams.thresh_opa_prune  # 0.005
    # ====================End of parameters====================

    opt.output_dir = os.path.join(opt.output_dir, "sd_gs", opt.model_path.split("/")[-1])

    # Creates save directory if it does not exist
    sugar_checkpoint_path = f'estimXX_sdfnormYY_601'.replace(
        'XX', str(sdf_estimation_factor).replace('.', '')
    ).replace('YY', str(sdf_better_normal_factor).replace('.', ''))
    os.makedirs(opt.output_dir, exist_ok=True)
    sugar_checkpoint_path = create_dir(opt.output_dir, sugar_checkpoint_path)
    os.makedirs(sugar_checkpoint_path, exist_ok=True)

    CONSOLE.print("-----Parsed parameters-----")
    CONSOLE.print("Source path:", )
    CONSOLE.print("Gaussian Splatting checkpoint path:", opt.model_path)
    CONSOLE.print("SUGAR checkpoint path:", sugar_checkpoint_path)
    CONSOLE.print("---------------------------")

    # ====================Load NeRF model and training data====================
    # -----Model parameters-----
    initialize_from_trained_3dgs = not dymodelparams.init_from_pcd
    sh_warmup = dymodelparams.init_from_pcd

    # Load dataset and 4dsh gaussian model
    CONSOLE.print(f"\nLoading config {opt.model_path}...")
    nerfmodel = FourDSHGaussianSplattingWrapper(
        source_path=opt.source_path,
        output_path=opt.model_path,
        pipeline=opt.rdpip,
        model_params=dymodelparams,
        pipeline_params=dypipelineparams,
        opt_params=dyoptimizationparams,
        time_ordered=False,
        duration=opt.time_duration,
        rot_4d=opt.rot_4d,
        force_sh_3d=opt.force_sh_3d,
        num_pts=opt.num_pts,
        num_pts_ratio=opt.num_pts_ratio,
        )
    # time_idx_dict = {value: idx for idx, value in enumerate(timestamps)}
    CONSOLE.print(f'{len(nerfmodel.train_cam_dataset)} training images detected.')

    CONSOLE.print(f'\n Camera resolution scaled to '
          f'{nerfmodel.image_height} x {nerfmodel.image_width}'
    )

    if args.exp_name is not None:
        checkpoint_path = os.path.join(opt.output_dir, args.exp_name, f'iteration_{args.iteration_to_load}.pt')
        assert os.path.exists(checkpoint_path), f"the checkpoint not found in {checkpoint_path}"
        CONSOLE.print(f"loaded checkpoint from {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location='cuda')
        state_dict = checkpoint['state_dict']
        pre_iteration = checkpoint['iteration']
        optimizer_state = checkpoint['optimizer_state_dict']
        points = state_dict['_points'].float().cuda()
        dy_points = state_dict['_dy_points'].float().cuda()
        features_dc = SH2RGB(state_dict['_features_dc'].squeeze(dim=1)).float()
        dy_colors = SH2RGB(state_dict['_dy_features_dc'].squeeze(dim=1)).float()
    else:
        CONSOLE.print("Initializing model from colmap point cloud")
        points = torch.tensor(np.asarray(nerfmodel.pcd.points)).float().cuda()
        features_dc = torch.tensor(np.asarray(nerfmodel.pcd.colors)).float()
        dy_points = None
        dy_colors = None

    # ====================Initialize SuGaR model====================
    # Construct SuGaR model
    sugar = SD_polymlp(
        nerfmodel=nerfmodel,
        rgbfunction=opt.rgbfunction,
        pipeline=opt.rdpip,
        points=points,
        colors=features_dc,
        time_duration=opt.time_duration,
        deformation_method=opt.deformation_method,
        dy_colors=dy_colors,
        dy_points=dy_points,
        initialize=True,
        sh_levels=3,
        learnable_positions=True,
        triangle_scale=1,
        keep_track_of_knn=regularize,
        knn_to_track=regularity_knn,
        freeze_gaussians=False,
        surface_mesh_to_bind=o3d_mesh,
        surface_mesh_thickness=None,
        learn_surface_mesh_positions=True,
        learn_surface_mesh_opacity=True,
        learn_surface_mesh_scales=True,
        n_gaussians_per_surface_triangle=1,
    )

    if hexplane:
        xyz_max = nerfmodel.pcd.points.max(axis=0)
        xyz_min = nerfmodel.pcd.points.min(axis=0)
        sugar.dy_gs_predictor.deformation.deformation_net.set_aabb(xyz_max, xyz_min)

    if args.exp_name is not None:
        sugar.load_state_dict(state_dict, strict=True)
        sugar.active_sh_level = 3

    CONSOLE.print(f'\nSuGaR model has been initialized.')
    CONSOLE.print(f'Checkpoints will be saved in {sugar_checkpoint_path}')

    torch.cuda.empty_cache()

    # ====================Initialize optimizer====================
    opt_params = OptimizationParams(dyoptimizationparams)

    cameras_spatial_extent = sugar.get_cameras_spatial_extent()
    optimizer = PNDGaussianOptimizer(sugar, opt_params, spatial_lr_scale=cameras_spatial_extent)
    if args.exp_name is not None:
        optimizer.load_state_dict(optimizer_state)
    CONSOLE.print("Optimizer initialized.")

    # ====================Initialize densifier====================
    gaussian_densifier = SD_BlurDensifier(
        sugar_model=sugar,
        sugar_optimizer=optimizer,
        grad_threshold=densify_grad_threshold,
        min_opacity=prune_opacity_threshold,
        max_screen_size=20,
        scene_extent=cameras_spatial_extent,
        percent_dense=dyoptimizationparams.percent_dense,
        )
    CONSOLE.print("Densifier initialized.")

    # ====================Create dataloader====================
    training_dataset = nerfmodel.train_cam_dataset
    training_dataloader = DataLoader(training_dataset, batch_size=opt.batch_size, shuffle=True, num_workers=8,
                                     collate_fn=lambda x: x, pin_memory=True, drop_last=True)

    # ====================Start training====================
    # logger setup
    # args.logger = 'none'
    if args.logger == 'wandb':
        import wandb
        wandb.init(project="3dgs_sd_sugar", name='60')
        logger = wandb
    elif args.logger == 'tb':
        from torch.utils.tensorboard import SummaryWriter
        logger = SummaryWriter(sugar_checkpoint_path)
    else:
        CONSOLE.print("Logger not available: not logging progress")
        logger = None

    sugar.train()

    train_losses = []

    progress = Progress(
        console=CONSOLE
    )
    progress_task = progress.add_task(description="Training", total=num_iterations)
    progress.start()

    best_psnr = 0.0
    best_avg_psnr = 0.0

    iteration = 0
    render_canonical = True
    pred_st_color = False

    if args.exp_name is not None:
        iteration = pre_iteration
        render_canonical = False
        # pred_st_color = True
        dynamic_mask_regularization = False

    mask_blur = torch.zeros(sugar.n_st_points + sugar.n_dy_points, device='cuda')
    size_thre = nerfmodel.image_height * nerfmodel.image_width / 5000

    for epoch in range(9_999_999):
        # batch training
        for data in training_dataloader:
            iteration += 1

            if iteration == 801:
                render_canonical = False
                # pred_st_color = True
                # torch.cuda.empty_cache()

            if iteration == 3000:
                dynamic_mask_regularization = False

            # Update learning rates
            optimizer.update_learning_rate(iteration)

            # Every 1000 its we increase the levels of SH up to a maximum degree
            if not initialize_from_trained_3dgs and (iteration % dyoptimizationparams.sh_increase_interval == 0):
                sugar.oneupSHdegree()

            batch_point_grad, batch_visibility_filter, batch_radii = [], [], []
            batch_dy_point_grad, batch_dy_visibility_filter, batch_dy_radii = [], [], []

            # We iterate per image in batch
            for i in range(opt.batch_size):
                gt_image, gs_camera, p3d_camera = data[i]
                gt_image = gt_image.cuda()
                gs_camera = gs_camera.cuda()
                p3d_camera = p3d_camera.cuda()

                outputs = sugar.render_image_mini_splatting(
                    nerf_camera=gs_camera,
                    p3d_camera=p3d_camera,
                    time_idx=None,
                    iteration=iteration,
                    verbose=False,
                    bg_color_channel=None,
                    pred_st_color=pred_st_color,
                    render_canonical=render_canonical,
                    render_static_only=False,
                    render_dynamic_only=False,
                    return_2d_radii=True,
                    return_opacities=enforce_entropy_regularization,
                    return_dynamic_gs=not render_canonical,
                )

                pred_rgb = outputs['image']
                radii = outputs['radii']
                visibility_filter = outputs['visibility_filter']
                viewspace_points = outputs['viewspace_points']

                area_max = outputs["area_max"]
                mask_blur = torch.logical_or(mask_blur, area_max > size_thre)

                # Compute loss
                L1 = l1_loss(pred_rgb, gt_image)
                Lssim = 1.0 - ssim(pred_rgb, gt_image)
                loss = (1.0 - dyoptimizationparams.lambda_dssim) * L1 + dyoptimizationparams.lambda_dssim * Lssim

                # dynamic loss
                mask = gs_camera.dynamic_mask
                mask = mask.unsqueeze(0).repeat(3, 1, 1)
                dyL1 = l1_loss_mask(pred_rgb * mask, gt_image * mask, mask)
                loss = loss + dyL1

                # loss dict used for logger
                losses = {'L1': L1.item(), 'Lssim': Lssim.item(), 'Lrgb': loss.item(), 'dyL1': dyL1.item()}

                # regularize hexplane
                if hexplane and not render_canonical:
                    tv_loss = sugar.dy_gs_predictor.deformation.compute_regulation(plane_tv_weight=0.0002, time_smoothness_weight=0.001, l1_time_planes_weight=0.0001)
                    losses['Ltv'] = tv_loss
                    loss = loss + tv_loss

                # regularize transmittance work with progressive_decrease_opacity()
                if densify_from_iter < iteration < densify_until_iter:
                    residual_transmittance = 1.0 - outputs['alpha']
                    Ltransmittance = 0.1 * residual_transmittance.mean()
                    losses['Ltransmittance'] = Ltransmittance
                    loss = loss + Ltransmittance

                if enforce_entropy_regularization and start_entropy_regularization_from < iteration < end_entropy_regularization_at:
                    if iteration == start_entropy_regularization_from + 1:
                        CONSOLE.print("[INFO] Starting entropy regularization.")
                    st_visibility_filter = visibility_filter[:sugar.n_st_points]
                    vis_opacities = sugar.strengths[st_visibility_filter]
                    Lentropy = entropy_regularization_factor * (
                            - vis_opacities * torch.log(vis_opacities + 1e-10)
                            - (1 - vis_opacities) * torch.log(1 - vis_opacities + 1e-10)).mean()
                    losses['Lentropy'] = Lentropy
                    loss = loss + Lentropy

                if iteration > 1500:
                    # size_mask = sugar.dy_scaling.max(dim=1).values > 0.1 * cameras_spatial_extent
                    # if size_mask.sum() > 0:
                    #     dy_scale = 0.1 * (sugar.dy_scaling[size_mask].max(dim=1).values - 0.1 * cameras_spatial_extent).mean()
                    #     losses['Lscale'] = dy_scale
                    #     loss = loss + dy_scale
                    size_mask = outputs['dy_scales'].max(dim=1).values > 0.12 * cameras_spatial_extent
                    if size_mask.sum() > 0:
                        dy_scale = 0.1 * (outputs['dy_scales'][size_mask].max(dim=1).values - 0.12 * cameras_spatial_extent).mean()
                        losses['Lscale'] = dy_scale
                        loss = loss + dy_scale

                    st_size_mask = sugar.scaling.max(dim=1).values > 0.1 * cameras_spatial_extent
                    if st_size_mask.sum() > 0:
                        st_scale = 0.1 * (sugar.scaling[st_size_mask].max(dim=1).values - 0.1 * cameras_spatial_extent).mean()
                        if 'Lscale' not in losses.keys():
                            losses['Lscale'] = st_scale
                        else:
                            losses['Lscale'] += st_scale
                        loss = loss + st_scale

                # let dynamic area to 0 in static gaussian
                if dynamic_mask_regularization and (iteration < 300):
                    st_render = sugar.render_image_mini_splatting(
                        nerf_camera=gs_camera,
                        p3d_camera=p3d_camera,
                        time_idx=None,
                        iteration=iteration,
                        render_static_only=True,
                        bg_color_channel=None,
                        render_canonical=render_canonical,
                        return_opacities=True,
                    )
                    st_rgb = st_render['image']
                    st_dy_rgb = st_rgb * mask
                    Lst = torch.sum(st_dy_rgb) / torch.sum(mask)
                    losses['Ldy_st'] = Lst
                    loss = loss + Lst

                # let static area to 0 in dynamic gaussian
                # or (iteration % 1000 > 900)
                if dynamic_mask_regularization and ((300 < iteration < 800)):
                    dy_render = sugar.render_image_mini_splatting(
                        nerf_camera=gs_camera,
                        p3d_camera=p3d_camera,
                        time_idx=None,
                        iteration=iteration,
                        render_dynamic_only=True,
                        bg_color_channel=None,
                        render_canonical=render_canonical,
                        return_opacities=True,
                    )
                    dy_rgb = dy_render['image']
                    dy_st_rgb = dy_rgb * ~mask
                    Ldy = torch.sum(dy_st_rgb) / torch.sum(~mask)
                    losses['Ldy_st'] = Ldy
                    loss = loss + Ldy

                # if iteration > 3000 and (iteration % 1000 > 900):
                #     st_render = sugar.render_image_mini_splatting(
                #         nerf_camera=gs_camera,
                #         p3d_camera=p3d_camera,
                #         time_idx=None,
                #         iteration=iteration,
                #         render_static_only=True,
                #         bg_color_channel=None,
                #         render_canonical=render_canonical,
                #         return_opacities=True,
                #     )
                #     st_rgb = st_render['image']
                #     st_st_rgb = st_rgb * ~mask
                #     Lstst = l1_loss_mask(st_st_rgb * ~mask, gt_image * ~mask, ~mask)
                #     losses['Lstst'] = Lstst
                #     loss = loss + Lstst

                # sdf regularization
                if regularize:
                    if iteration > regularize_from:
                        if (iteration >= start_reset_neighbors_from) and (
                                (iteration == regularize_from + 1) or (iteration % reset_neighbors_every == 0)):
                            sugar.reset_neighbors()

                        if iteration > start_sdf_regularization_from:
                            if iteration == start_sdf_regularization_from + 1:
                                best_psnr = 0.0
                                best_avg_psnr = 0.0
                                CONSOLE.print("[INFO] Starting SDF regularization.")

                            sampling_mask = visibility_filter[:sugar.n_st_points]

                            if (use_sdf_estimation_loss or enforce_samples_to_be_on_surface) and iteration > start_sdf_estimation_from:

                                fov_camera = p3d_camera

                                # Render a depth map using gaussian splatting
                                if backpropagate_gradients_through_depth:
                                    depth = outputs['depth'].transpose(0, 1).transpose(1, 2)
                                    depth = depth[..., 0]
                                else:
                                    with torch.no_grad():
                                        depth = outputs['depth'].transpose(0, 1).transpose(1, 2)
                                        depth = depth[..., 0]

                            # If needed, compute which gaussians are close to the surface in the depth map.
                            # Then, we sample points only in these gaussians.
                            # TODO: Compute projections only for gaussians in visibility filter.
                            # TODO: Is the torch.no_grad() a good idea?
                            if sample_only_in_gaussians_close_to_surface:
                                with torch.no_grad():
                                    gaussian_to_camera = torch.nn.functional.normalize(fov_camera.get_camera_center() - sugar.points, dim=-1)
                                    gaussian_centers_in_camera_space = fov_camera.get_world_to_view_transform().transform_points(sugar.points)

                                    gaussian_centers_z = gaussian_centers_in_camera_space[..., 2] + 0.
                                    gaussian_centers_map_z = sugar.get_points_depth_in_depth_map(fov_camera, depth,
                                                                                                 gaussian_centers_in_camera_space)

                                    gaussian_standard_deviations = (
                                            sugar.scaling * quaternion_apply(quaternion_invert(sugar.quaternions), gaussian_to_camera)
                                    ).norm(dim=-1)

                                    gaussians_close_to_surface = (gaussian_centers_map_z - gaussian_centers_z).abs() < close_gaussian_threshold * gaussian_standard_deviations
                                    sampling_mask = sampling_mask * gaussians_close_to_surface

                            n_gaussians_in_sampling = sampling_mask.sum()
                            if n_gaussians_in_sampling > 0:
                                n_samples = n_samples_for_sdf_regularization
                                if n_samples > sugar.n_st_points:
                                    n_samples = sugar.n_st_points

                                sdf_samples, sdf_gaussian_idx = sugar.sample_points_in_gaussians(
                                    num_samples=n_samples,
                                    sampling_scale_factor=sdf_sampling_scale_factor,  # 1.5
                                    mask=sampling_mask,
                                    probabilities_proportional_to_volume=sdf_sampling_proportional_to_volume,  # False
                                )

                                if use_sdf_estimation_loss or use_sdf_better_normal_loss:  # True
                                    fields = sugar.get_field_values(
                                        sdf_samples, sdf_gaussian_idx,
                                        return_sdf=(use_sdf_estimation_loss or enforce_samples_to_be_on_surface) and (
                                                sdf_estimation_mode == 'sdf') and iteration > start_sdf_estimation_from,
                                        density_threshold=density_threshold,
                                        density_factor=density_factor,
                                        return_sdf_grad=False,
                                        sdf_grad_max_value=10.,
                                        return_closest_gaussian_opacities=use_sdf_better_normal_loss and iteration > start_sdf_better_normal_from,
                                        return_beta=(use_sdf_estimation_loss or enforce_samples_to_be_on_surface) and (
                                                sdf_estimation_mode == 'density') and iteration > start_sdf_estimation_from,
                                    )

                                if (use_sdf_estimation_loss or enforce_samples_to_be_on_surface) and iteration > start_sdf_estimation_from:
                                    # Compute the depth of the points in the gaussians
                                    sdf_samples_in_camera_space = fov_camera.get_world_to_view_transform().transform_points(sdf_samples)
                                    sdf_samples_z = sdf_samples_in_camera_space[..., 2] + 0.
                                    proj_mask = sdf_samples_z > fov_camera.znear
                                    sdf_samples_map_z = sugar.get_points_depth_in_depth_map(fov_camera, depth,
                                                                                            sdf_samples_in_camera_space[proj_mask])
                                    sdf_estimation = sdf_samples_map_z - sdf_samples_z[proj_mask]

                                    if not sample_only_in_gaussians_close_to_surface:  # not False
                                        raise NotImplementedError("Not implemented yet.")

                                    with torch.no_grad():
                                        if normalize_by_sdf_std:
                                            sdf_sample_std = gaussian_standard_deviations[sdf_gaussian_idx][proj_mask]
                                        else:
                                            sdf_sample_std = sugar.get_cameras_spatial_extent() / 10.

                                    if use_sdf_estimation_loss:  # True
                                        if sdf_estimation_mode == 'sdf':
                                            sdf_values = fields['sdf'][proj_mask]
                                            if squared_sdf_estimation_loss:
                                                sdf_estimation_loss = ((sdf_values - sdf_estimation.abs()) / sdf_sample_std).pow(2)
                                            else:
                                                sdf_estimation_loss = (sdf_values - sdf_estimation.abs()).abs() / sdf_sample_std
                                            Lsdf = sdf_estimation_factor * sdf_estimation_loss.clamp(
                                                max=10. * sugar.get_cameras_spatial_extent()).mean()
                                            losses['Lsdf'] = Lsdf
                                            loss = loss + Lsdf
                                        elif sdf_estimation_mode == 'density':
                                            beta = fields['beta'][proj_mask]
                                            densities = fields['density'][proj_mask]
                                            target_densities = torch.exp(-0.5 * sdf_estimation.pow(2) / beta.pow(2))
                                            if squared_sdf_estimation_loss:
                                                sdf_estimation_loss = ((densities - target_densities)).pow(2)
                                            else:
                                                sdf_estimation_loss = (densities - target_densities).abs()
                                            Ldensity = sdf_estimation_factor * sdf_estimation_loss.mean()
                                            losses['Ldensity'] = Ldensity
                                            loss = loss + Ldensity
                                        else:
                                            raise ValueError(f"Unknown sdf_estimation_mode: {sdf_estimation_mode}")

                                    if enforce_samples_to_be_on_surface:  # False
                                        if squared_samples_on_surface_loss:
                                            samples_on_surface_loss = (sdf_estimation / sdf_sample_std).pow(2)
                                        else:
                                            samples_on_surface_loss = sdf_estimation.abs() / sdf_sample_std
                                        Less = samples_on_surface_factor * samples_on_surface_loss.clamp(
                                            max=10. * sugar.get_cameras_spatial_extent()).mean()
                                        losses['Less'] = Less
                                        loss = loss + Less

                                if use_sdf_better_normal_loss and (iteration > start_sdf_better_normal_from):

                                    closest_gaussians_idx = sugar.knn_idx[sdf_gaussian_idx]
                                    # Compute minimum scaling
                                    closest_min_scaling = sugar.scaling.min(dim=-1)[0][closest_gaussians_idx].detach().view(
                                        len(sdf_samples), -1)

                                    # Compute normals and flip their sign if needed
                                    closest_gaussian_normals = sugar.get_normals(estimate_from_points=False)[closest_gaussians_idx]
                                    samples_gaussian_normals = sugar.get_normals(estimate_from_points=False)[sdf_gaussian_idx]
                                    closest_gaussian_normals = closest_gaussian_normals * torch.sign(
                                        (closest_gaussian_normals * samples_gaussian_normals[:, None]).sum(dim=-1, keepdim=True)
                                    ).detach()

                                    # Compute weights for normal regularization, based on the gradient of the sdf
                                    closest_gaussian_opacities = fields[
                                        'closest_gaussian_opacities'].detach()  # Shape is (n_samples, n_neighbors)
                                    normal_weights = ((sdf_samples[:, None] - sugar.points[
                                        closest_gaussians_idx]) * closest_gaussian_normals).sum(
                                        dim=-1).abs()  # Shape is (n_samples, n_neighbors)
                                    if sdf_better_normal_gradient_through_normal_only:
                                        normal_weights = normal_weights.detach()
                                    normal_weights = closest_gaussian_opacities * normal_weights / closest_min_scaling.clamp(
                                        min=1e-6) ** 2  # Shape is (n_samples, n_neighbors)

                                    # The weights should have a sum of 1 because of the eikonal constraint
                                    normal_weights_sum = normal_weights.sum(dim=-1).detach()  # Shape is (n_samples,)
                                    normal_weights = normal_weights / normal_weights_sum.unsqueeze(-1).clamp(
                                        min=1e-6)  # Shape is (n_samples, n_neighbors)

                                    # Compute regularization loss
                                    sdf_better_normal_loss = (
                                            samples_gaussian_normals - (normal_weights[..., None] * closest_gaussian_normals).sum(
                                        dim=-2)
                                    ).pow(2).sum(dim=-1)  # Shape is (n_samples,)
                                    Lsbn = sdf_better_normal_factor * sdf_better_normal_loss.mean()
                                    losses['Lsbn'] = Lsbn
                                    loss = loss + Lsbn
                            else:
                                CONSOLE.log("WARNING: No gaussians available for sampling.")

                # Update parameters
                loss = loss / opt.batch_size
                loss.backward()
                losses['loss'] = loss.item()

                # batch dict used for densification
                if opt.batch_size > 1:
                    points_grad = viewspace_points.grad[:sugar.n_st_points]
                    batch_point_grad.append(torch.norm(points_grad[:, :2], dim=-1))
                    batch_radii.append(radii[:sugar.n_st_points:])
                    batch_visibility_filter.append(visibility_filter[:sugar.n_st_points])

                    dy_points_grad = viewspace_points.grad[sugar.n_st_points:]
                    batch_dy_point_grad.append(torch.norm(dy_points_grad[:, :2], dim=-1))
                    batch_dy_radii.append(radii[sugar.n_st_points:])
                    batch_dy_visibility_filter.append(visibility_filter[sugar.n_st_points:])

            if opt.batch_size > 1:
                # compute batch grad
                visibility_count = torch.stack(batch_visibility_filter, 1).sum(1)
                visibility_filter = visibility_count > 0

                radii = torch.stack(batch_radii, 1).max(1)[0]

                batch_viewspace_point_grad = torch.stack(batch_point_grad, 1).sum(1)
                batch_viewspace_point_grad[visibility_filter] = batch_viewspace_point_grad[visibility_filter] * opt.batch_size / visibility_count[visibility_filter]
                batch_viewspace_point_grad = batch_viewspace_point_grad.unsqueeze(1)

                dy_visibility_count = torch.stack(batch_dy_visibility_filter, 1).sum(1)
                dy_visibility_filter = dy_visibility_count > 0

                dy_radii = torch.stack(batch_dy_radii, 1).max(1)[0]

                batch_viewspace_dy_point_grad = torch.stack(batch_dy_point_grad, 1).sum(1)
                batch_viewspace_dy_point_grad[dy_visibility_filter] = batch_viewspace_dy_point_grad[dy_visibility_filter] * opt.batch_size / dy_visibility_count[dy_visibility_filter]
                batch_viewspace_dy_point_grad = batch_viewspace_dy_point_grad.unsqueeze(1)

            with torch.no_grad():
                # logger
                test_psnr, avg_psnr = logger_eval(args.logger, logger, iteration, losses, None, save_milestones,
                                                  training_dataset, nerfmodel.test_cam_dataset, sugar, sugar.render_image_mini_splatting,
                                                  render_canonical=render_canonical, pred_st_color=pred_st_color)

                # Print loss
                train_losses.append(loss.detach().item())
                # if iteration % 2 == 0:
                progress.update(progress_task, advance=1, description=f"Iteration={iteration}, loss: {loss.item():>6f}, l1: {L1.item():>6f}, Lssim: {Lssim.item():>6f}")

                # Save model
                if iteration in save_milestones:
                    if test_psnr >= best_psnr:
                        best_psnr = test_psnr
                        CONSOLE.print("[ITER {}] Saving best checkpoint".format(iteration))
                        model_path = os.path.join(sugar_checkpoint_path, f'best.pt')
                        sugar.save_model(path=model_path, iteration=iteration)
                    else:
                        if avg_psnr >= best_avg_psnr:
                            best_avg_psnr = avg_psnr
                            CONSOLE.print("[ITER {}] Saving best avg checkpoint".format(iteration))
                            model_path = os.path.join(sugar_checkpoint_path, f'best_avg.pt')
                            sugar.save_model(path=model_path, iteration=iteration)
                if iteration in save_iteration:
                    model_path = os.path.join(sugar_checkpoint_path, f'iteration_{iteration}.pt')
                    sugar.save_model(path=model_path, iteration=iteration, optimizer_state_dict=optimizer.state_dict())

            # Densification
            with torch.no_grad():
                if iteration < densify_until_iter:
                    if opt.batch_size == 1:
                        gaussian_densifier.update_densification_stats(viewspace_points, radii[:sugar.n_st_points], visibility_filter[:sugar.n_st_points])
                        gaussian_densifier.update_dy_densification_stats(viewspace_points, radii[sugar.n_st_points:],
                                                                         visibility_filter[sugar.n_st_points:])
                    else:
                        gaussian_densifier.max_radii2D[visibility_filter] = torch.max(gaussian_densifier.max_radii2D[visibility_filter],
                                                                                      radii[visibility_filter])
                        gaussian_densifier.update_densification_stats_grad(batch_viewspace_point_grad, visibility_filter)

                        gaussian_densifier.dy_max_radii2D[dy_visibility_filter] = torch.max(gaussian_densifier.dy_max_radii2D[dy_visibility_filter],
                                                                                      dy_radii[dy_visibility_filter])
                        gaussian_densifier.update_dy_densification_stats_grad(batch_viewspace_dy_point_grad, dy_visibility_filter)

                    if iteration > densify_from_iter and iteration % densification_interval == 0:
                        # size_threshold = 20 if iteration > opacity_reset_interval else None
                        gaussian_densifier.densify_and_prune(mask_blur, densify_grad_threshold, prune_opacity_threshold,
                                                             cameras_spatial_extent)
                        mask_blur = torch.zeros(sugar.n_st_points + sugar.n_dy_points, device='cuda')

                        gaussian_densifier.progressive_decrease_opacity()
                        gaussian_densifier.progressive_decrease_dy_opacity()

                        if regularize and (iteration > regularize_from) and (iteration >= start_reset_neighbors_from):
                            sugar.reset_neighbors()  # update neighbor

                # Prune low-opacity gaussians for optimizing triangles
                if iteration > 7000 and iteration % prune_low_opacity_gaussians_interval == 0:
                    prune_mask = gaussian_densifier.prune_st_opacity(prune_hard_opacity_threshold)
                    gaussian_densifier.prune_st_points(prune_mask)
                    # prune_mask = gaussian_densifier.prune_dy_opacity(prune_hard_opacity_threshold)
                    # gaussian_densifier.prune_dy_points(prune_mask)
                    CONSOLE.print(f'[INFO] Pruning finished: {sugar.n_st_points} st gaussians left ')
                    mask_blur = torch.zeros(sugar.n_st_points + sugar.n_dy_points, device='cuda')

                    if regularize and iteration >= start_reset_neighbors_from:
                        sugar.reset_neighbors()

                    torch.cuda.empty_cache()

            # Optimization step
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            # with torch.no_grad():
            #     sugar._trbf_scale.data = torch.clamp(sugar._trbf_scale.data, min=0.00001)

            if iteration >= num_iterations:
                progress.stop()
                sys.exit(0)


def sd_decouple_sugar_trainer_60_ms(args):
    # importance prune on dynamic gaussians
    # ====================Parameters====================
    opt = args.opt

    # Regularization
    dynamic_mask_regularization = True
    hexplane = True if opt.deformation_method == 'hex' else False
    enforce_entropy_regularization = True
    if enforce_entropy_regularization:
        start_entropy_regularization_from = 7000  # 7000
        end_entropy_regularization_at = 15_000  # 9000
        entropy_regularization_factor = 0.1

    regularize_sdf = True
    if regularize_sdf:
        beta_mode = 'average'  # 'learnable', 'average' or 'weighted_average'

        start_sdf_regularization_from = start_entropy_regularization_from + 2000  # 9000

        use_sdf_estimation_loss = True
        enforce_samples_to_be_on_surface = False
        if use_sdf_estimation_loss or enforce_samples_to_be_on_surface:
            sdf_estimation_mode = 'sdf'  # 'sdf' or 'density'
            # sdf_estimation_factor = 0.2  # 0.1 or 0.2?
            samples_on_surface_factor = 0.2  # 0.05

            squared_sdf_estimation_loss = False
            squared_samples_on_surface_loss = False

            normalize_by_sdf_std = False

            start_sdf_estimation_from = start_sdf_regularization_from

            sample_only_in_gaussians_close_to_surface = True
            close_gaussian_threshold = 2.  # 2.

            backpropagate_gradients_through_depth = True  # True

        density_factor = 1. / 16.  # Should be equal to 1. / regularity_knn
        if (use_sdf_estimation_loss or enforce_samples_to_be_on_surface) and sdf_estimation_mode == 'density':
            density_factor = 1.

        use_sdf_better_normal_loss = True
        if use_sdf_better_normal_loss:
            start_sdf_better_normal_from = start_sdf_regularization_from
            # sdf_better_normal_factor = 0.2  # 0.1 or 0.2?
            sdf_better_normal_gradient_through_normal_only = True

        density_threshold = 1.  # 0.5 * density_factor
        n_samples_for_sdf_regularization = 300_000  # 300_000  1_000_000
        sdf_sampling_scale_factor = 1.5
        sdf_sampling_proportional_to_volume = False
    else:
        beta_mode = None

    if regularize_sdf:
        regularize = True
        regularity_knn = 16  # 16
        regularity_samples = -1  # Retry with 1000, 10000
        reset_neighbors_every = 500  # 500 until now
        regularize_from = start_sdf_regularization_from  # 0 until now
        start_reset_neighbors_from = regularize_from + 1  # 0 until now (should be equal to regularize_from + 1?)
    else:
        regularize = False
        regularity_knn = 0

    # not bind_to_surface_mesh in this stage
    o3d_mesh = None

    # Opacity management
    prune_low_opacity_gaussians_interval = 3000  # [6000, 7000, 9_000]
    prune_hard_opacity_threshold = 0.5

    # parameters from config file
    sdf_estimation_factor = args.estimation_factor
    sdf_better_normal_factor = args.normal_factor
    dymodelparams = args.DyModelParams
    dyoptimizationparams = args.DyOptimizationParams
    dypipelineparams = args.DyPipelineParams

    #
    num_iterations = dyoptimizationparams.iterations
    if enforce_entropy_regularization:
        end_entropy_regularization_at = num_iterations
    # -----Log and save-----
    save_milestones = [i for i in range(0, num_iterations+1, 500)]
    save_iteration = [7000, 9000]

    # Densifier and pruning
    densify_from_iter = dyoptimizationparams.densify_from_iter  # 100
    densify_until_iter = dyoptimizationparams.densify_until_iter  # 15_000

    densification_interval = dyoptimizationparams.densification_interval  # 100
    opacity_reset_interval = dyoptimizationparams.opacity_reset_interval  # 3000
    densify_grad_threshold = dyoptimizationparams.densify_grad_threshold  # 0.0002
    prune_opacity_threshold = dyoptimizationparams.thresh_opa_prune  # 0.005
    # ====================End of parameters====================

    opt.output_dir = os.path.join(opt.output_dir, "sd_gs", opt.model_path.split("/")[-1])

    # Creates save directory if it does not exist
    sugar_checkpoint_path = f'estimXX_sdfnormYY_60'.replace(
        'XX', str(sdf_estimation_factor).replace('.', '')
    ).replace('YY', str(sdf_better_normal_factor).replace('.', ''))
    os.makedirs(opt.output_dir, exist_ok=True)
    sugar_checkpoint_path = create_dir(opt.output_dir, sugar_checkpoint_path)
    os.makedirs(sugar_checkpoint_path, exist_ok=True)

    CONSOLE.print("-----Parsed parameters-----")
    CONSOLE.print("Source path:", )
    CONSOLE.print("Gaussian Splatting checkpoint path:", opt.model_path)
    CONSOLE.print("SUGAR checkpoint path:", sugar_checkpoint_path)
    CONSOLE.print("---------------------------")

    # ====================Load NeRF model and training data====================
    # -----Model parameters-----
    initialize_from_trained_3dgs = not dymodelparams.init_from_pcd
    sh_warmup = dymodelparams.init_from_pcd

    # Load dataset and 4dsh gaussian model
    CONSOLE.print(f"\nLoading config {opt.model_path}...")
    nerfmodel = FourDSHGaussianSplattingWrapper(
        source_path=opt.source_path,
        output_path=opt.model_path,
        pipeline=opt.rdpip,
        model_params=dymodelparams,
        pipeline_params=dypipelineparams,
        opt_params=dyoptimizationparams,
        time_ordered=False,
        duration=opt.time_duration,
        rot_4d=opt.rot_4d,
        force_sh_3d=opt.force_sh_3d,
        num_pts=opt.num_pts,
        num_pts_ratio=opt.num_pts_ratio,
        )
    # time_idx_dict = {value: idx for idx, value in enumerate(timestamps)}
    CONSOLE.print(f'{len(nerfmodel.train_cam_dataset)} training images detected.')

    CONSOLE.print(f'\n Camera resolution scaled to '
          f'{nerfmodel.image_height} x {nerfmodel.image_width}'
    )

    if args.exp_name is not None:
        checkpoint_path = os.path.join(opt.output_dir, args.exp_name, f'iteration_{args.iteration_to_load}.pt')
        assert os.path.exists(checkpoint_path), f"the checkpoint not found in {checkpoint_path}"
        CONSOLE.print(f"loaded checkpoint from {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location='cuda')
        state_dict = checkpoint['state_dict']
        pre_iteration = checkpoint['iteration']
        optimizer_state = checkpoint['optimizer_state_dict']
        points = state_dict['_points'].float().cuda()
        dy_points = state_dict['_dy_points'].float().cuda()
        features_dc = SH2RGB(state_dict['_features_dc'].squeeze(dim=1)).float()
        dy_colors = SH2RGB(state_dict['_dy_features_dc'].squeeze(dim=1)).float()
    else:
        CONSOLE.print("Initializing model from colmap point cloud")
        points = torch.tensor(np.asarray(nerfmodel.pcd.points)).float().cuda()
        features_dc = torch.tensor(np.asarray(nerfmodel.pcd.colors)).float()
        dy_points = None
        dy_colors = None

    # ====================Initialize SuGaR model====================
    # Construct SuGaR model
    sugar = SD_polymlp(
        nerfmodel=nerfmodel,
        rgbfunction=opt.rgbfunction,
        pipeline=opt.rdpip,
        points=points,
        colors=features_dc,
        time_duration=opt.time_duration,
        deformation_method=opt.deformation_method,
        dy_colors=dy_colors,
        dy_points=dy_points,
        initialize=True,
        sh_levels=3,
        learnable_positions=True,
        triangle_scale=1,
        keep_track_of_knn=regularize,
        knn_to_track=regularity_knn,
        freeze_gaussians=False,
        surface_mesh_to_bind=o3d_mesh,
        surface_mesh_thickness=None,
        learn_surface_mesh_positions=True,
        learn_surface_mesh_opacity=True,
        learn_surface_mesh_scales=True,
        n_gaussians_per_surface_triangle=1,
    )

    if hexplane:
        xyz_max = nerfmodel.pcd.points.max(axis=0)
        xyz_min = nerfmodel.pcd.points.min(axis=0)
        sugar.dy_gs_predictor.deformation.deformation_net.set_aabb(xyz_max, xyz_min)

    if args.exp_name is not None:
        sugar.load_state_dict(state_dict, strict=True)
        sugar.active_sh_level = 3

    CONSOLE.print(f'\nSuGaR model has been initialized.')
    CONSOLE.print(f'Checkpoints will be saved in {sugar_checkpoint_path}')

    torch.cuda.empty_cache()

    # ====================Initialize optimizer====================
    opt_params = OptimizationParams(dyoptimizationparams)

    cameras_spatial_extent = sugar.get_cameras_spatial_extent()
    optimizer = PNDGaussianOptimizer(sugar, opt_params, spatial_lr_scale=cameras_spatial_extent)
    if args.exp_name is not None:
        optimizer.load_state_dict(optimizer_state)
    CONSOLE.print("Optimizer initialized.")

    # ====================Initialize densifier====================
    gaussian_densifier = SD_MSDyDensifier(
        sugar_model=sugar,
        sugar_optimizer=optimizer,
        grad_threshold=densify_grad_threshold,
        min_opacity=prune_opacity_threshold,
        max_screen_size=20,
        scene_extent=cameras_spatial_extent,
        percent_dense=dyoptimizationparams.percent_dense,
        )
    CONSOLE.print("Densifier initialized.")

    # ====================Create dataloader====================
    training_dataset = nerfmodel.train_cam_dataset
    training_dataloader = DataLoader(training_dataset, batch_size=opt.batch_size, shuffle=True, num_workers=8,
                                     collate_fn=lambda x: x, pin_memory=True, drop_last=True)

    # ====================Start training====================
    # logger setup
    # args.logger = 'none'
    if args.logger == 'wandb':
        import wandb
        wandb.init(project="3dgs_sd_sugar", name='60')
        logger = wandb
    elif args.logger == 'tb':
        from torch.utils.tensorboard import SummaryWriter
        logger = SummaryWriter(sugar_checkpoint_path)
    else:
        CONSOLE.print("Logger not available: not logging progress")
        logger = None

    sugar.train()

    train_losses = []

    progress = Progress(
        console=CONSOLE
    )
    progress_task = progress.add_task(description="Training", total=num_iterations)
    progress.start()

    best_psnr = 0.0
    best_avg_psnr = 0.0

    iteration = 0
    render_canonical = True
    pred_st_color = False

    if args.exp_name is not None:
        iteration = pre_iteration
        render_canonical = False
        # pred_st_color = True
        dynamic_mask_regularization = False

    size_thre = nerfmodel.image_height * nerfmodel.image_width / 5000

    for epoch in range(9_999_999):
        # batch training
        if iteration >= 3000 and epoch % 4 == 0:
            gaussian_densifier.importance_prune(factor=1.0)
            gaussian_densifier.mask_blur_dy = torch.zeros(sugar.n_dy_points, device='cuda')
        gaussian_densifier.reinit_importance()

        for data in training_dataloader:
            iteration += 1

            if iteration == 801:
                render_canonical = False
                # pred_st_color = True
                # torch.cuda.empty_cache()

            if iteration == 3000:
                dynamic_mask_regularization = False

            # Update learning rates
            optimizer.update_learning_rate(iteration)

            # Every 1000 its we increase the levels of SH up to a maximum degree
            if not initialize_from_trained_3dgs and (iteration % dyoptimizationparams.sh_increase_interval == 0):
                sugar.oneupSHdegree()

            batch_point_grad, batch_visibility_filter, batch_radii = [], [], []
            batch_dy_point_grad, batch_dy_visibility_filter, batch_dy_radii = [], [], []

            # We iterate per image in batch
            for i in range(opt.batch_size):
                gt_image, gs_camera, p3d_camera = data[i]
                gt_image = gt_image.cuda()
                gs_camera = gs_camera.cuda()
                p3d_camera = p3d_camera.cuda()

                outputs = sugar.render_image_mini_splatting(
                    nerf_camera=gs_camera,
                    p3d_camera=p3d_camera,
                    time_idx=None,
                    iteration=iteration,
                    verbose=False,
                    bg_color_channel=None,
                    pred_st_color=pred_st_color,
                    render_canonical=render_canonical,
                    render_static_only=False,
                    render_dynamic_only=False,
                    return_2d_radii=True,
                    return_opacities=enforce_entropy_regularization,
                    return_dynamic_gs=not render_canonical,
                )

                pred_rgb = outputs['image']
                radii = outputs['radii']
                visibility_filter = outputs['visibility_filter']
                viewspace_points = outputs['viewspace_points']

                n_st_points = sugar.n_st_points
                # split blur guassian from mini-splatting
                area_max = outputs["area_max"]
                gaussian_densifier.mask_blur_st = torch.logical_or(gaussian_densifier.mask_blur_st, area_max[:n_st_points] > size_thre)
                gaussian_densifier.mask_blur_dy = torch.logical_or(gaussian_densifier.mask_blur_dy, area_max[n_st_points:] > size_thre)

                # compute importance score
                accum_weights = outputs["accum_weights"]
                area_proj = outputs["area_proj"]
                # gaussian_densifier.accum_area_max_st = gaussian_densifier.accum_area_max_st + area_max[:n_st_points]
                gaussian_densifier.accum_area_max_dy = gaussian_densifier.accum_area_max_dy + area_max[n_st_points:]
                # gaussian_densifier.imp_score_st = gaussian_densifier.imp_score_st + accum_weights[:n_st_points]
                gaussian_densifier.imp_score_dy = gaussian_densifier.imp_score_dy + accum_weights[n_st_points:]
                # gaussian_densifier.imp_score_st[gaussian_densifier.accum_area_max_st == 0] = 0
                gaussian_densifier.imp_score_dy[gaussian_densifier.accum_area_max_dy == 0] = 0

                # Compute loss
                L1 = l1_loss(pred_rgb, gt_image)
                Lssim = 1.0 - ssim(pred_rgb, gt_image)
                loss = (1.0 - dyoptimizationparams.lambda_dssim) * L1 + dyoptimizationparams.lambda_dssim * Lssim

                # dynamic loss
                mask = gs_camera.dynamic_mask
                mask = mask.unsqueeze(0).repeat(3, 1, 1)
                dyL1 = l1_loss_mask(pred_rgb * mask, gt_image * mask, mask)
                loss = loss + dyL1

                # loss dict used for logger
                losses = {'L1': L1.item(), 'Lssim': Lssim.item(), 'Lrgb': loss.item(), 'dyL1': dyL1.item()}

                # regularize hexplane
                if hexplane and not render_canonical:
                    tv_loss = sugar.dy_gs_predictor.deformation.compute_regulation(plane_tv_weight=0.0002, time_smoothness_weight=0.001, l1_time_planes_weight=0.0001)
                    losses['Ltv'] = tv_loss
                    loss = loss + tv_loss

                # regularize transmittance work with progressive_decrease_opacity()
                if densify_from_iter < iteration < densify_until_iter:
                    residual_transmittance = 1.0 - outputs['alpha']
                    Ltransmittance = 0.1 * residual_transmittance.mean()
                    losses['Ltransmittance'] = Ltransmittance
                    loss = loss + Ltransmittance

                if enforce_entropy_regularization and start_entropy_regularization_from < iteration < end_entropy_regularization_at:
                    if iteration == start_entropy_regularization_from + 1:
                        CONSOLE.print("[INFO] Starting entropy regularization.")
                    st_visibility_filter = visibility_filter[:sugar.n_st_points]
                    vis_opacities = sugar.strengths[st_visibility_filter]
                    Lentropy = entropy_regularization_factor * (
                            - vis_opacities * torch.log(vis_opacities + 1e-10)
                            - (1 - vis_opacities) * torch.log(1 - vis_opacities + 1e-10)).mean()
                    losses['Lentropy'] = Lentropy
                    loss = loss + Lentropy

                if iteration > 1500:
                    dy_size_mask = sugar.dy_scaling.max(dim=1).values > 0.1 * cameras_spatial_extent
                    if dy_size_mask.sum() > 0:
                        dy_scale = 0.1 * (sugar.dy_scaling[dy_size_mask].max(dim=1).values - 0.1 * cameras_spatial_extent).mean()
                        losses['Lscale'] = dy_scale
                        loss = loss + dy_scale

                    size_mask = outputs['dy_scales'].max(dim=1).values > 0.12 * cameras_spatial_extent
                    if size_mask.sum() > 0:
                        timed_dy_scale = 0.1 * (outputs['dy_scales'][size_mask].max(dim=1).values - 0.12 * cameras_spatial_extent).mean()
                        if 'Lscale' not in losses.keys():
                            losses['Lscale'] = timed_dy_scale
                        else:
                            losses['Lscale'] += timed_dy_scale
                        loss = loss + timed_dy_scale

                    st_size_mask = sugar.scaling.max(dim=1).values > 0.1 * cameras_spatial_extent
                    if st_size_mask.sum() > 0:
                        st_scale = 0.1 * (sugar.scaling[st_size_mask].max(dim=1).values - 0.1 * cameras_spatial_extent).mean()
                        if 'Lscale' not in losses.keys():
                            losses['Lscale'] = st_scale
                        else:
                            losses['Lscale'] += st_scale
                        loss = loss + st_scale

                # let dynamic area to 0 in static gaussian
                if dynamic_mask_regularization and (iteration < 300):
                    st_render = sugar.render_image_mini_splatting(
                        nerf_camera=gs_camera,
                        p3d_camera=p3d_camera,
                        time_idx=None,
                        iteration=iteration,
                        render_static_only=True,
                        bg_color_channel=None,
                        render_canonical=render_canonical,
                        return_opacities=True,
                    )
                    st_rgb = st_render['image']
                    st_dy_rgb = st_rgb * mask
                    Lst = torch.sum(st_dy_rgb) / torch.sum(mask)
                    losses['Ldy_st'] = Lst
                    loss = loss + Lst

                # let static area to 0 in dynamic gaussian
                # or (iteration % 1000 > 900)
                if dynamic_mask_regularization and ((300 < iteration < 800)):
                    dy_render = sugar.render_image_mini_splatting(
                        nerf_camera=gs_camera,
                        p3d_camera=p3d_camera,
                        time_idx=None,
                        iteration=iteration,
                        render_dynamic_only=True,
                        bg_color_channel=None,
                        render_canonical=render_canonical,
                        return_opacities=True,
                    )
                    dy_rgb = dy_render['image']
                    dy_st_rgb = dy_rgb * ~mask
                    Ldy = torch.sum(dy_st_rgb) / torch.sum(~mask)
                    losses['Ldy_st'] = Ldy
                    loss = loss + Ldy

                # if iteration > 3000 and (iteration % 1000 > 900):
                #     st_render = sugar.render_image_mini_splatting(
                #         nerf_camera=gs_camera,
                #         p3d_camera=p3d_camera,
                #         time_idx=None,
                #         iteration=iteration,
                #         render_static_only=True,
                #         bg_color_channel=None,
                #         render_canonical=render_canonical,
                #         return_opacities=True,
                #     )
                #     st_rgb = st_render['image']
                #     st_st_rgb = st_rgb * ~mask
                #     Lstst = l1_loss_mask(st_st_rgb * ~mask, gt_image * ~mask, ~mask)
                #     losses['Lstst'] = Lstst
                #     loss = loss + Lstst

                # sdf regularization
                if regularize:
                    if iteration > regularize_from:
                        if (iteration >= start_reset_neighbors_from) and (
                                (iteration == regularize_from + 1) or (iteration % reset_neighbors_every == 0)):
                            sugar.reset_neighbors()

                        if iteration > start_sdf_regularization_from:
                            if iteration == start_sdf_regularization_from + 1:
                                best_psnr = 0.0
                                best_avg_psnr = 0.0
                                CONSOLE.print("[INFO] Starting SDF regularization.")

                            sampling_mask = visibility_filter[:sugar.n_st_points]

                            if (use_sdf_estimation_loss or enforce_samples_to_be_on_surface) and iteration > start_sdf_estimation_from:

                                fov_camera = p3d_camera

                                # Render a depth map using gaussian splatting
                                if backpropagate_gradients_through_depth:
                                    depth = outputs['depth'].transpose(0, 1).transpose(1, 2)
                                    depth = depth[..., 0]
                                else:
                                    with torch.no_grad():
                                        depth = outputs['depth'].transpose(0, 1).transpose(1, 2)
                                        depth = depth[..., 0]

                            # If needed, compute which gaussians are close to the surface in the depth map.
                            # Then, we sample points only in these gaussians.
                            # TODO: Compute projections only for gaussians in visibility filter.
                            # TODO: Is the torch.no_grad() a good idea?
                            if sample_only_in_gaussians_close_to_surface:
                                with torch.no_grad():
                                    gaussian_to_camera = torch.nn.functional.normalize(fov_camera.get_camera_center() - sugar.points, dim=-1)
                                    gaussian_centers_in_camera_space = fov_camera.get_world_to_view_transform().transform_points(sugar.points)

                                    gaussian_centers_z = gaussian_centers_in_camera_space[..., 2] + 0.
                                    gaussian_centers_map_z = sugar.get_points_depth_in_depth_map(fov_camera, depth,
                                                                                                 gaussian_centers_in_camera_space)

                                    gaussian_standard_deviations = (
                                            sugar.scaling * quaternion_apply(quaternion_invert(sugar.quaternions), gaussian_to_camera)
                                    ).norm(dim=-1)

                                    gaussians_close_to_surface = (gaussian_centers_map_z - gaussian_centers_z).abs() < close_gaussian_threshold * gaussian_standard_deviations
                                    sampling_mask = sampling_mask * gaussians_close_to_surface

                            n_gaussians_in_sampling = sampling_mask.sum()
                            if n_gaussians_in_sampling > 0:
                                n_samples = n_samples_for_sdf_regularization
                                if n_samples > sugar.n_st_points:
                                    n_samples = sugar.n_st_points

                                sdf_samples, sdf_gaussian_idx = sugar.sample_points_in_gaussians(
                                    num_samples=n_samples,
                                    sampling_scale_factor=sdf_sampling_scale_factor,  # 1.5
                                    mask=sampling_mask,
                                    probabilities_proportional_to_volume=sdf_sampling_proportional_to_volume,  # False
                                )

                                if use_sdf_estimation_loss or use_sdf_better_normal_loss:  # True
                                    fields = sugar.get_field_values(
                                        sdf_samples, sdf_gaussian_idx,
                                        return_sdf=(use_sdf_estimation_loss or enforce_samples_to_be_on_surface) and (
                                                sdf_estimation_mode == 'sdf') and iteration > start_sdf_estimation_from,
                                        density_threshold=density_threshold,
                                        density_factor=density_factor,
                                        return_sdf_grad=False,
                                        sdf_grad_max_value=10.,
                                        return_closest_gaussian_opacities=use_sdf_better_normal_loss and iteration > start_sdf_better_normal_from,
                                        return_beta=(use_sdf_estimation_loss or enforce_samples_to_be_on_surface) and (
                                                sdf_estimation_mode == 'density') and iteration > start_sdf_estimation_from,
                                    )

                                if (use_sdf_estimation_loss or enforce_samples_to_be_on_surface) and iteration > start_sdf_estimation_from:
                                    # Compute the depth of the points in the gaussians
                                    sdf_samples_in_camera_space = fov_camera.get_world_to_view_transform().transform_points(sdf_samples)
                                    sdf_samples_z = sdf_samples_in_camera_space[..., 2] + 0.
                                    proj_mask = sdf_samples_z > fov_camera.znear
                                    sdf_samples_map_z = sugar.get_points_depth_in_depth_map(fov_camera, depth,
                                                                                            sdf_samples_in_camera_space[proj_mask])
                                    sdf_estimation = sdf_samples_map_z - sdf_samples_z[proj_mask]

                                    if not sample_only_in_gaussians_close_to_surface:  # not False
                                        raise NotImplementedError("Not implemented yet.")

                                    with torch.no_grad():
                                        if normalize_by_sdf_std:
                                            sdf_sample_std = gaussian_standard_deviations[sdf_gaussian_idx][proj_mask]
                                        else:
                                            sdf_sample_std = sugar.get_cameras_spatial_extent() / 10.

                                    if use_sdf_estimation_loss:  # True
                                        if sdf_estimation_mode == 'sdf':
                                            sdf_values = fields['sdf'][proj_mask]
                                            if squared_sdf_estimation_loss:
                                                sdf_estimation_loss = ((sdf_values - sdf_estimation.abs()) / sdf_sample_std).pow(2)
                                            else:
                                                sdf_estimation_loss = (sdf_values - sdf_estimation.abs()).abs() / sdf_sample_std
                                            Lsdf = sdf_estimation_factor * sdf_estimation_loss.clamp(
                                                max=10. * sugar.get_cameras_spatial_extent()).mean()
                                            losses['Lsdf'] = Lsdf
                                            loss = loss + Lsdf
                                        elif sdf_estimation_mode == 'density':
                                            beta = fields['beta'][proj_mask]
                                            densities = fields['density'][proj_mask]
                                            target_densities = torch.exp(-0.5 * sdf_estimation.pow(2) / beta.pow(2))
                                            if squared_sdf_estimation_loss:
                                                sdf_estimation_loss = ((densities - target_densities)).pow(2)
                                            else:
                                                sdf_estimation_loss = (densities - target_densities).abs()
                                            Ldensity = sdf_estimation_factor * sdf_estimation_loss.mean()
                                            losses['Ldensity'] = Ldensity
                                            loss = loss + Ldensity
                                        else:
                                            raise ValueError(f"Unknown sdf_estimation_mode: {sdf_estimation_mode}")

                                    if enforce_samples_to_be_on_surface:  # False
                                        if squared_samples_on_surface_loss:
                                            samples_on_surface_loss = (sdf_estimation / sdf_sample_std).pow(2)
                                        else:
                                            samples_on_surface_loss = sdf_estimation.abs() / sdf_sample_std
                                        Less = samples_on_surface_factor * samples_on_surface_loss.clamp(
                                            max=10. * sugar.get_cameras_spatial_extent()).mean()
                                        losses['Less'] = Less
                                        loss = loss + Less

                                if use_sdf_better_normal_loss and (iteration > start_sdf_better_normal_from):

                                    closest_gaussians_idx = sugar.knn_idx[sdf_gaussian_idx]
                                    # Compute minimum scaling
                                    closest_min_scaling = sugar.scaling.min(dim=-1)[0][closest_gaussians_idx].detach().view(
                                        len(sdf_samples), -1)

                                    # Compute normals and flip their sign if needed
                                    closest_gaussian_normals = sugar.get_normals(estimate_from_points=False)[closest_gaussians_idx]
                                    samples_gaussian_normals = sugar.get_normals(estimate_from_points=False)[sdf_gaussian_idx]
                                    closest_gaussian_normals = closest_gaussian_normals * torch.sign(
                                        (closest_gaussian_normals * samples_gaussian_normals[:, None]).sum(dim=-1, keepdim=True)
                                    ).detach()

                                    # Compute weights for normal regularization, based on the gradient of the sdf
                                    closest_gaussian_opacities = fields[
                                        'closest_gaussian_opacities'].detach()  # Shape is (n_samples, n_neighbors)
                                    normal_weights = ((sdf_samples[:, None] - sugar.points[
                                        closest_gaussians_idx]) * closest_gaussian_normals).sum(
                                        dim=-1).abs()  # Shape is (n_samples, n_neighbors)
                                    if sdf_better_normal_gradient_through_normal_only:
                                        normal_weights = normal_weights.detach()
                                    normal_weights = closest_gaussian_opacities * normal_weights / closest_min_scaling.clamp(
                                        min=1e-6) ** 2  # Shape is (n_samples, n_neighbors)

                                    # The weights should have a sum of 1 because of the eikonal constraint
                                    normal_weights_sum = normal_weights.sum(dim=-1).detach()  # Shape is (n_samples,)
                                    normal_weights = normal_weights / normal_weights_sum.unsqueeze(-1).clamp(
                                        min=1e-6)  # Shape is (n_samples, n_neighbors)

                                    # Compute regularization loss
                                    sdf_better_normal_loss = (
                                            samples_gaussian_normals - (normal_weights[..., None] * closest_gaussian_normals).sum(
                                        dim=-2)
                                    ).pow(2).sum(dim=-1)  # Shape is (n_samples,)
                                    Lsbn = sdf_better_normal_factor * sdf_better_normal_loss.mean()
                                    losses['Lsbn'] = Lsbn
                                    loss = loss + Lsbn
                            else:
                                CONSOLE.log("WARNING: No gaussians available for sampling.")

                # Update parameters
                loss = loss / opt.batch_size
                loss.backward()
                losses['loss'] = loss.item()

                # batch dict used for densification
                if opt.batch_size > 1:
                    points_grad = viewspace_points.grad[:sugar.n_st_points]
                    batch_point_grad.append(torch.norm(points_grad[:, :2], dim=-1))
                    batch_radii.append(radii[:sugar.n_st_points:])
                    batch_visibility_filter.append(visibility_filter[:sugar.n_st_points])

                    dy_points_grad = viewspace_points.grad[sugar.n_st_points:]
                    batch_dy_point_grad.append(torch.norm(dy_points_grad[:, :2], dim=-1))
                    batch_dy_radii.append(radii[sugar.n_st_points:])
                    batch_dy_visibility_filter.append(visibility_filter[sugar.n_st_points:])

            if opt.batch_size > 1:
                # compute batch grad
                visibility_count = torch.stack(batch_visibility_filter, 1).sum(1)
                visibility_filter = visibility_count > 0

                radii = torch.stack(batch_radii, 1).max(1)[0]

                batch_viewspace_point_grad = torch.stack(batch_point_grad, 1).sum(1)
                batch_viewspace_point_grad[visibility_filter] = batch_viewspace_point_grad[visibility_filter] * opt.batch_size / visibility_count[visibility_filter]
                batch_viewspace_point_grad = batch_viewspace_point_grad.unsqueeze(1)

                dy_visibility_count = torch.stack(batch_dy_visibility_filter, 1).sum(1)
                dy_visibility_filter = dy_visibility_count > 0

                dy_radii = torch.stack(batch_dy_radii, 1).max(1)[0]

                batch_viewspace_dy_point_grad = torch.stack(batch_dy_point_grad, 1).sum(1)
                batch_viewspace_dy_point_grad[dy_visibility_filter] = batch_viewspace_dy_point_grad[dy_visibility_filter] * opt.batch_size / dy_visibility_count[dy_visibility_filter]
                batch_viewspace_dy_point_grad = batch_viewspace_dy_point_grad.unsqueeze(1)

            with torch.no_grad():
                # logger
                test_psnr, avg_psnr = logger_eval(args.logger, logger, iteration, losses, None, save_milestones,
                                                  training_dataset, nerfmodel.test_cam_dataset, sugar, sugar.render_image_mini_splatting,
                                                  render_canonical=render_canonical, pred_st_color=pred_st_color)

                # Print loss
                train_losses.append(loss.detach().item())
                # if iteration % 2 == 0:
                progress.update(progress_task, advance=1, description=f"Iteration={iteration}, loss: {loss.item():>6f}, l1: {L1.item():>6f}, Lssim: {Lssim.item():>6f}")

                # Save model
                if iteration in save_milestones:
                    if test_psnr >= best_psnr:
                        best_psnr = test_psnr
                        CONSOLE.print("[ITER {}] Saving best checkpoint".format(iteration))
                        model_path = os.path.join(sugar_checkpoint_path, f'best.pt')
                        sugar.save_model(path=model_path, iteration=iteration)
                    else:
                        if avg_psnr >= best_avg_psnr:
                            best_avg_psnr = avg_psnr
                            CONSOLE.print("[ITER {}] Saving best avg checkpoint".format(iteration))
                            model_path = os.path.join(sugar_checkpoint_path, f'best_avg.pt')
                            sugar.save_model(path=model_path, iteration=iteration)
                if iteration in save_iteration:
                    model_path = os.path.join(sugar_checkpoint_path, f'iteration_{iteration}.pt')
                    sugar.save_model(path=model_path, iteration=iteration, optimizer_state_dict=optimizer.state_dict())

            # Densification
            with torch.no_grad():
                if iteration < densify_until_iter:
                    if opt.batch_size == 1:
                        gaussian_densifier.update_densification_stats(viewspace_points, radii[:sugar.n_st_points], visibility_filter[:sugar.n_st_points])
                        gaussian_densifier.update_dy_densification_stats(viewspace_points, radii[sugar.n_st_points:],
                                                                         visibility_filter[sugar.n_st_points:])
                    else:
                        gaussian_densifier.max_radii2D[visibility_filter] = torch.max(gaussian_densifier.max_radii2D[visibility_filter],
                                                                                      radii[visibility_filter])
                        gaussian_densifier.update_densification_stats_grad(batch_viewspace_point_grad, visibility_filter)

                        gaussian_densifier.dy_max_radii2D[dy_visibility_filter] = torch.max(gaussian_densifier.dy_max_radii2D[dy_visibility_filter],
                                                                                      dy_radii[dy_visibility_filter])
                        gaussian_densifier.update_dy_densification_stats_grad(batch_viewspace_dy_point_grad, dy_visibility_filter)

                    if iteration > densify_from_iter and iteration % densification_interval == 0:
                        # size_threshold = 20 if iteration > opacity_reset_interval else None
                        gaussian_densifier.densify_and_prune(densify_grad_threshold, prune_opacity_threshold,
                                                             cameras_spatial_extent)

                        gaussian_densifier.mask_blur_st = torch.zeros(sugar.n_st_points, device='cuda')
                        gaussian_densifier.mask_blur_dy = torch.zeros(sugar.n_dy_points, device='cuda')

                        gaussian_densifier.progressive_decrease_opacity()
                        gaussian_densifier.progressive_decrease_dy_opacity()

                        if regularize and (iteration > regularize_from) and (iteration >= start_reset_neighbors_from):
                            sugar.reset_neighbors()  # update neighbor

                # Prune low-opacity gaussians for optimizing triangles
                if iteration > 7000 and iteration % prune_low_opacity_gaussians_interval == 0:
                    prune_mask = gaussian_densifier.prune_st_opacity(prune_hard_opacity_threshold)
                    gaussian_densifier.prune_st_points(prune_mask)
                    # prune_mask = gaussian_densifier.prune_dy_opacity(prune_hard_opacity_threshold)
                    # gaussian_densifier.prune_dy_points(prune_mask)
                    gaussian_densifier.mask_blur_st = torch.zeros(sugar.n_st_points, device='cuda')
                    gaussian_densifier.mask_blur_dy = torch.zeros(sugar.n_dy_points, device='cuda')
                    CONSOLE.print(f'[INFO] Pruning finished: {sugar.n_st_points} st gaussians left ')

                    if regularize and iteration >= start_reset_neighbors_from:
                        sugar.reset_neighbors()

                    torch.cuda.empty_cache()

            # Optimization step
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            # with torch.no_grad():
            #     sugar._trbf_scale.data = torch.clamp(sugar._trbf_scale.data, min=0.00001)

            if iteration >= num_iterations:
                progress.stop()
                sys.exit(0)


def sd_decouple_sugar_trainer_60(args):
    # ====================Parameters====================
    opt = args.opt

    # Regularization
    dynamic_mask_regularization = True
    hexplane = True if opt.deformation_method == 'hex' else False
    enforce_entropy_regularization = True
    if enforce_entropy_regularization:
        start_entropy_regularization_from = 7000  # 7000
        end_entropy_regularization_at = 15_000  # 9000
        entropy_regularization_factor = 0.1

    regularize_sdf = True
    if regularize_sdf:
        beta_mode = 'average'  # 'learnable', 'average' or 'weighted_average'

        start_sdf_regularization_from = start_entropy_regularization_from + 2000  # 9000

        use_sdf_estimation_loss = True
        enforce_samples_to_be_on_surface = False
        if use_sdf_estimation_loss or enforce_samples_to_be_on_surface:
            sdf_estimation_mode = 'sdf'  # 'sdf' or 'density'
            # sdf_estimation_factor = 0.2  # 0.1 or 0.2?
            samples_on_surface_factor = 0.2  # 0.05

            squared_sdf_estimation_loss = False
            squared_samples_on_surface_loss = False

            normalize_by_sdf_std = False

            start_sdf_estimation_from = start_sdf_regularization_from

            sample_only_in_gaussians_close_to_surface = True
            close_gaussian_threshold = 2.  # 2.

            backpropagate_gradients_through_depth = True  # True

        density_factor = 1. / 16.  # Should be equal to 1. / regularity_knn
        if (use_sdf_estimation_loss or enforce_samples_to_be_on_surface) and sdf_estimation_mode == 'density':
            density_factor = 1.

        use_sdf_better_normal_loss = True
        if use_sdf_better_normal_loss:
            start_sdf_better_normal_from = start_sdf_regularization_from
            # sdf_better_normal_factor = 0.2  # 0.1 or 0.2?
            sdf_better_normal_gradient_through_normal_only = True

        density_threshold = 1.  # 0.5 * density_factor
        n_samples_for_sdf_regularization = 300_000  # 300_000  1_000_000
        sdf_sampling_scale_factor = 1.5
        sdf_sampling_proportional_to_volume = False
    else:
        beta_mode = None

    if regularize_sdf:
        regularize = True
        regularity_knn = 16  # 16
        regularity_samples = -1  # Retry with 1000, 10000
        reset_neighbors_every = 500  # 500 until now
        regularize_from = start_sdf_regularization_from  # 0 until now
        start_reset_neighbors_from = regularize_from + 1  # 0 until now (should be equal to regularize_from + 1?)
    else:
        regularize = False
        regularity_knn = 0

    # not bind_to_surface_mesh in this stage
    o3d_mesh = None

    # Opacity management
    prune_low_opacity_gaussians_interval = 3000  # [6000, 7000, 9_000]
    prune_hard_opacity_threshold = 0.5

    # parameters from config file
    sdf_estimation_factor = args.estimation_factor
    sdf_better_normal_factor = args.normal_factor
    dymodelparams = args.DyModelParams
    dyoptimizationparams = args.DyOptimizationParams
    dypipelineparams = args.DyPipelineParams

    #
    num_iterations = dyoptimizationparams.iterations
    if enforce_entropy_regularization:
        end_entropy_regularization_at = num_iterations
    # -----Log and save-----
    save_milestones = [i for i in range(0, num_iterations+1, 500)]
    save_iteration = [7000, 9000]

    # Densifier and pruning
    densify_from_iter = dyoptimizationparams.densify_from_iter  # 100
    densify_until_iter = dyoptimizationparams.densify_until_iter  # 15_000

    densification_interval = dyoptimizationparams.densification_interval  # 100
    opacity_reset_interval = dyoptimizationparams.opacity_reset_interval  # 3000
    densify_grad_threshold = dyoptimizationparams.densify_grad_threshold  # 0.0002
    prune_opacity_threshold = dyoptimizationparams.thresh_opa_prune  # 0.005
    # ====================End of parameters====================

    opt.output_dir = os.path.join(opt.output_dir, "sd_gs", opt.model_path.split("/")[-1])

    # Creates save directory if it does not exist
    sugar_checkpoint_path = f'estimXX_sdfnormYY_60'.replace(
        'XX', str(sdf_estimation_factor).replace('.', '')
    ).replace('YY', str(sdf_better_normal_factor).replace('.', ''))
    os.makedirs(opt.output_dir, exist_ok=True)
    sugar_checkpoint_path = create_dir(opt.output_dir, sugar_checkpoint_path)
    os.makedirs(sugar_checkpoint_path, exist_ok=True)

    CONSOLE.print("-----Parsed parameters-----")
    CONSOLE.print("Source path:", )
    CONSOLE.print("Gaussian Splatting checkpoint path:", opt.model_path)
    CONSOLE.print("SUGAR checkpoint path:", sugar_checkpoint_path)
    CONSOLE.print("---------------------------")

    # ====================Load NeRF model and training data====================
    # -----Model parameters-----
    initialize_from_trained_3dgs = not dymodelparams.init_from_pcd
    sh_warmup = dymodelparams.init_from_pcd

    # Load dataset and 4dsh gaussian model
    CONSOLE.print(f"\nLoading config {opt.model_path}...")
    nerfmodel = FourDSHGaussianSplattingWrapper(
        source_path=opt.source_path,
        output_path=opt.model_path,
        pipeline=opt.rdpip,
        model_params=dymodelparams,
        pipeline_params=dypipelineparams,
        opt_params=dyoptimizationparams,
        time_ordered=False,
        duration=opt.time_duration,
        rot_4d=opt.rot_4d,
        force_sh_3d=opt.force_sh_3d,
        num_pts=opt.num_pts,
        num_pts_ratio=opt.num_pts_ratio,
        )
    # time_idx_dict = {value: idx for idx, value in enumerate(timestamps)}
    CONSOLE.print(f'{len(nerfmodel.train_cam_dataset)} training images detected.')

    CONSOLE.print(f'\n Camera resolution scaled to '
          f'{nerfmodel.image_height} x {nerfmodel.image_width}'
    )

    if args.exp_name is not None:
        checkpoint_path = os.path.join(opt.output_dir, args.exp_name, f'iteration_{args.iteration_to_load}.pt')
        assert os.path.exists(checkpoint_path), f"the checkpoint not found in {checkpoint_path}"
        CONSOLE.print(f"loaded checkpoint from {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location='cuda')
        state_dict = checkpoint['state_dict']
        pre_iteration = checkpoint['iteration']
        optimizer_state = checkpoint['optimizer_state_dict']
        points = state_dict['_points'].float().cuda()
        dy_points = state_dict['_dy_points'].float().cuda()
        features_dc = SH2RGB(state_dict['_features_dc'].squeeze(dim=1)).float()
        dy_colors = SH2RGB(state_dict['_dy_features_dc'].squeeze(dim=1)).float()
    else:
        CONSOLE.print("Initializing model from colmap point cloud")
        points = torch.tensor(np.asarray(nerfmodel.pcd.points)).float().cuda()
        features_dc = torch.tensor(np.asarray(nerfmodel.pcd.colors)).float()
        dy_points = None
        dy_colors = None

    # ====================Initialize SuGaR model====================
    # Construct SuGaR model
    sugar = SD_polymlp(
        nerfmodel=nerfmodel,
        rgbfunction=opt.rgbfunction,
        pipeline=opt.rdpip,
        points=points,
        colors=features_dc,
        time_duration=opt.time_duration,
        deformation_method=opt.deformation_method,
        dy_colors=dy_colors,
        dy_points=dy_points,
        initialize=True,
        sh_levels=3,
        learnable_positions=True,
        triangle_scale=1,
        keep_track_of_knn=regularize,
        knn_to_track=regularity_knn,
        freeze_gaussians=False,
        surface_mesh_to_bind=o3d_mesh,
        surface_mesh_thickness=None,
        learn_surface_mesh_positions=True,
        learn_surface_mesh_opacity=True,
        learn_surface_mesh_scales=True,
        n_gaussians_per_surface_triangle=1,
    )

    if hexplane:
        xyz_max = nerfmodel.pcd.points.max(axis=0)
        xyz_min = nerfmodel.pcd.points.min(axis=0)
        sugar.dy_gs_predictor.deformation.deformation_net.set_aabb(xyz_max, xyz_min)

    if args.exp_name is not None:
        sugar.load_state_dict(state_dict, strict=True)
        sugar.active_sh_level = 3

    CONSOLE.print(f'\nSuGaR model has been initialized.')
    CONSOLE.print(f'Checkpoints will be saved in {sugar_checkpoint_path}')

    torch.cuda.empty_cache()

    # ====================Initialize optimizer====================
    opt_params = OptimizationParams(dyoptimizationparams)

    cameras_spatial_extent = sugar.get_cameras_spatial_extent()
    optimizer = PNDGaussianOptimizer(sugar, opt_params, spatial_lr_scale=cameras_spatial_extent)
    if args.exp_name is not None:
        optimizer.load_state_dict(optimizer_state)
    CONSOLE.print("Optimizer initialized.")

    # ====================Initialize densifier====================
    gaussian_densifier = SD_PolyDensifier(
        sugar_model=sugar,
        sugar_optimizer=optimizer,
        grad_threshold=densify_grad_threshold,
        min_opacity=prune_opacity_threshold,
        max_screen_size=20,
        scene_extent=cameras_spatial_extent,
        percent_dense=dyoptimizationparams.percent_dense,
        )
    CONSOLE.print("Densifier initialized.")

    # ====================Create dataloader====================
    training_dataset = nerfmodel.train_cam_dataset
    training_dataloader = DataLoader(training_dataset, batch_size=opt.batch_size, shuffle=True, num_workers=4,
                                     collate_fn=lambda x: x, pin_memory=True, drop_last=True)

    # ====================Start training====================
    # logger setup
    # args.logger = 'none'
    if args.logger == 'wandb':
        import wandb
        wandb.init(project="3dgs_sd_sugar")
        logger = wandb
    elif args.logger == 'tb':
        from torch.utils.tensorboard import SummaryWriter
        logger = SummaryWriter(sugar_checkpoint_path)
    else:
        CONSOLE.print("Logger not available: not logging progress")
        logger = None

    sugar.train()

    train_losses = []

    progress = Progress(
        console=CONSOLE
    )
    progress_task = progress.add_task(description="Training", total=num_iterations)
    progress.start()

    best_psnr = 0.0
    best_avg_psnr = 0.0

    iteration = 0
    render_canonical = True
    pred_st_color = False
    if args.exp_name is not None:
        iteration = pre_iteration
        render_canonical = False
        # pred_st_color = True
        dynamic_mask_regularization = False

    for epoch in range(9_999_999):
        # batch training
        for data in training_dataloader:
            iteration += 1

            if iteration == 801:
                render_canonical = False
                # pred_st_color = True
                # torch.cuda.empty_cache()

            if iteration == 3000:
                dynamic_mask_regularization = False

            # Update learning rates
            optimizer.update_learning_rate(iteration)

            # Every 1000 its we increase the levels of SH up to a maximum degree
            if not initialize_from_trained_3dgs and (iteration % dyoptimizationparams.sh_increase_interval == 0):
                sugar.oneupSHdegree()

            batch_point_grad, batch_visibility_filter, batch_radii = [], [], []
            batch_dy_point_grad, batch_dy_visibility_filter, batch_dy_radii = [], [], []

            # We iterate per image in batch
            for i in range(opt.batch_size):
                gt_image, gs_camera, p3d_camera = data[i]
                gt_image = gt_image.cuda()
                gs_camera = gs_camera.cuda()
                p3d_camera = p3d_camera.cuda()

                outputs = sugar.render_image_3d_gaussian_rasterizer(
                    nerf_camera=gs_camera,
                    p3d_camera=p3d_camera,
                    time_idx=None,
                    iteration=iteration,
                    verbose=False,
                    bg_color_channel=None,
                    pred_st_color=pred_st_color,
                    render_canonical=render_canonical,
                    render_static_only=False,
                    render_dynamic_only=False,
                    return_2d_radii=True,
                    return_opacities=enforce_entropy_regularization,
                    return_dynamic_gs=not render_canonical,
                )

                pred_rgb = outputs['image']
                radii = outputs['radii']
                visibility_filter = outputs['visibility_filter']
                viewspace_points = outputs['viewspace_points']

                # Compute loss
                L1 = l1_loss(pred_rgb, gt_image)
                Lssim = 1.0 - ssim(pred_rgb, gt_image)
                loss = (1.0 - dyoptimizationparams.lambda_dssim) * L1 + dyoptimizationparams.lambda_dssim * Lssim

                # dynamic loss
                mask = gs_camera.dynamic_mask
                mask = mask.unsqueeze(0).repeat(3, 1, 1)
                dyL1 = l1_loss_mask(pred_rgb * mask, gt_image * mask, mask)
                loss = loss + dyL1

                # loss dict used for logger
                losses = {'L1': L1.item(), 'Lssim': Lssim.item(), 'Lrgb': loss.item(), 'dyL1': dyL1.item()}

                # regularize hexplane
                if hexplane and not render_canonical:
                    tv_loss = sugar.dy_gs_predictor.deformation.compute_regulation(plane_tv_weight=0.0002, time_smoothness_weight=0.001, l1_time_planes_weight=0.0001)
                    losses['Ltv'] = tv_loss
                    loss = loss + tv_loss

                # regularize transmittance work with progressive_decrease_opacity()
                if densify_from_iter < iteration < densify_until_iter:
                    residual_transmittance = 1.0 - outputs['alpha']
                    Ltransmittance = 0.1 * residual_transmittance.mean()
                    losses['Ltransmittance'] = Ltransmittance
                    loss = loss + Ltransmittance

                if enforce_entropy_regularization and start_entropy_regularization_from < iteration < end_entropy_regularization_at:
                    if iteration == start_entropy_regularization_from + 1:
                        CONSOLE.print("[INFO] Starting entropy regularization.")
                    st_visibility_filter = visibility_filter[:sugar.n_st_points]
                    vis_opacities = sugar.strengths[st_visibility_filter]
                    Lentropy = entropy_regularization_factor * (
                            - vis_opacities * torch.log(vis_opacities + 1e-10)
                            - (1 - vis_opacities) * torch.log(1 - vis_opacities + 1e-10)).mean()
                    losses['Lentropy'] = Lentropy
                    loss = loss + Lentropy

                if iteration > 1500:
                    # size_mask = sugar.dy_scaling.max(dim=1).values > 0.1 * cameras_spatial_extent
                    # if size_mask.sum() > 0:
                    #     dy_scale = 0.1 * (sugar.dy_scaling[size_mask].max(dim=1).values - 0.1 * cameras_spatial_extent).mean()
                    #     losses['Lscale'] = dy_scale
                    #     loss = loss + dy_scale
                    size_mask = outputs['dy_scales'].max(dim=1).values > 0.1 * cameras_spatial_extent
                    if size_mask.sum() > 0:
                        dy_scale = 0.1 * (outputs['dy_scales'][size_mask].max(dim=1).values - 0.1 * cameras_spatial_extent).mean()
                        losses['Lscale'] = dy_scale
                        loss = loss + dy_scale

                    st_size_mask = sugar.scaling.max(dim=1).values > 0.1 * cameras_spatial_extent
                    if st_size_mask.sum() > 0:
                        st_scale = 0.1 * (sugar.scaling[st_size_mask].max(dim=1).values - 0.1 * cameras_spatial_extent).mean()
                        if 'Lscale' not in losses.keys():
                            losses['Lscale'] = st_scale
                        else:
                            losses['Lscale'] += st_scale
                        loss = loss + st_scale

                # let dynamic area to 0 in static gaussian
                if dynamic_mask_regularization and (iteration < 200):
                    st_render = sugar.render_image_3d_gaussian_rasterizer(
                        nerf_camera=gs_camera,
                        p3d_camera=p3d_camera,
                        time_idx=None,
                        iteration=iteration,
                        render_static_only=True,
                        bg_color_channel=None,
                        render_canonical=render_canonical,
                        return_opacities=True,
                    )
                    st_rgb = st_render['image']
                    st_dy_rgb = st_rgb * mask
                    Lst = torch.sum(st_dy_rgb) / torch.sum(mask)
                    losses['Ldy_st'] = Lst
                    loss = loss + Lst

                # let static area to 0 in dynamic gaussian
                if dynamic_mask_regularization and ((200 < iteration < 800) or (iteration % 1000 > 900)):
                    dy_render = sugar.render_image_3d_gaussian_rasterizer(
                        nerf_camera=gs_camera,
                        p3d_camera=p3d_camera,
                        time_idx=None,
                        iteration=iteration,
                        render_dynamic_only=True,
                        bg_color_channel=None,
                        render_canonical=render_canonical,
                        return_opacities=True,
                    )
                    dy_rgb = dy_render['image']
                    dy_st_rgb = dy_rgb * ~mask
                    Ldy = torch.sum(dy_st_rgb) / torch.sum(~mask)
                    losses['Ldy_st'] = Ldy
                    loss = loss + Ldy

                # if iteration > 3000 and (iteration % 1000 > 900):
                #     st_render = sugar.render_image_3d_gaussian_rasterizer(
                #         nerf_camera=gs_camera,
                #         p3d_camera=p3d_camera,
                #         time_idx=None,
                #         iteration=iteration,
                #         render_static_only=True,
                #         bg_color_channel=None,
                #         render_canonical=render_canonical,
                #         return_opacities=True,
                #     )
                #     st_rgb = st_render['image']
                #     st_st_rgb = st_rgb * ~mask
                #     Lstst = l1_loss_mask(st_st_rgb * ~mask, gt_image * ~mask, ~mask)
                #     losses['Lstst'] = Lstst
                #     loss = loss + Lstst

                # sdf regularization
                if regularize:
                    if iteration > regularize_from:
                        if (iteration >= start_reset_neighbors_from) and (
                                (iteration == regularize_from + 1) or (iteration % reset_neighbors_every == 0)):
                            sugar.reset_neighbors()

                        if iteration > start_sdf_regularization_from:
                            if iteration == start_sdf_regularization_from + 1:
                                best_psnr = 0.0
                                best_avg_psnr = 0.0
                                CONSOLE.print("[INFO] Starting SDF regularization.")

                            sampling_mask = visibility_filter[:sugar.n_st_points]

                            if (use_sdf_estimation_loss or enforce_samples_to_be_on_surface) and iteration > start_sdf_estimation_from:

                                fov_camera = p3d_camera

                                # Render a depth map using gaussian splatting
                                if backpropagate_gradients_through_depth:
                                    depth = outputs['depth'].transpose(0, 1).transpose(1, 2)
                                    depth = depth[..., 0]
                                else:
                                    with torch.no_grad():
                                        depth = outputs['depth'].transpose(0, 1).transpose(1, 2)
                                        depth = depth[..., 0]

                            # If needed, compute which gaussians are close to the surface in the depth map.
                            # Then, we sample points only in these gaussians.
                            # TODO: Compute projections only for gaussians in visibility filter.
                            # TODO: Is the torch.no_grad() a good idea?
                            if sample_only_in_gaussians_close_to_surface:
                                with torch.no_grad():
                                    gaussian_to_camera = torch.nn.functional.normalize(fov_camera.get_camera_center() - sugar.points, dim=-1)
                                    gaussian_centers_in_camera_space = fov_camera.get_world_to_view_transform().transform_points(sugar.points)

                                    gaussian_centers_z = gaussian_centers_in_camera_space[..., 2] + 0.
                                    gaussian_centers_map_z = sugar.get_points_depth_in_depth_map(fov_camera, depth,
                                                                                                 gaussian_centers_in_camera_space)

                                    gaussian_standard_deviations = (
                                            sugar.scaling * quaternion_apply(quaternion_invert(sugar.quaternions), gaussian_to_camera)
                                    ).norm(dim=-1)

                                    gaussians_close_to_surface = (gaussian_centers_map_z - gaussian_centers_z).abs() < close_gaussian_threshold * gaussian_standard_deviations
                                    sampling_mask = sampling_mask * gaussians_close_to_surface

                            n_gaussians_in_sampling = sampling_mask.sum()
                            if n_gaussians_in_sampling > 0:
                                n_samples = n_samples_for_sdf_regularization
                                if n_samples > sugar.n_st_points:
                                    n_samples = sugar.n_st_points

                                sdf_samples, sdf_gaussian_idx = sugar.sample_points_in_gaussians(
                                    num_samples=n_samples,
                                    sampling_scale_factor=sdf_sampling_scale_factor,  # 1.5
                                    mask=sampling_mask,
                                    probabilities_proportional_to_volume=sdf_sampling_proportional_to_volume,  # False
                                )

                                if use_sdf_estimation_loss or use_sdf_better_normal_loss:  # True
                                    fields = sugar.get_field_values(
                                        sdf_samples, sdf_gaussian_idx,
                                        return_sdf=(use_sdf_estimation_loss or enforce_samples_to_be_on_surface) and (
                                                sdf_estimation_mode == 'sdf') and iteration > start_sdf_estimation_from,
                                        density_threshold=density_threshold,
                                        density_factor=density_factor,
                                        return_sdf_grad=False,
                                        sdf_grad_max_value=10.,
                                        return_closest_gaussian_opacities=use_sdf_better_normal_loss and iteration > start_sdf_better_normal_from,
                                        return_beta=(use_sdf_estimation_loss or enforce_samples_to_be_on_surface) and (
                                                sdf_estimation_mode == 'density') and iteration > start_sdf_estimation_from,
                                    )

                                if (use_sdf_estimation_loss or enforce_samples_to_be_on_surface) and iteration > start_sdf_estimation_from:
                                    # Compute the depth of the points in the gaussians
                                    sdf_samples_in_camera_space = fov_camera.get_world_to_view_transform().transform_points(sdf_samples)
                                    sdf_samples_z = sdf_samples_in_camera_space[..., 2] + 0.
                                    proj_mask = sdf_samples_z > fov_camera.znear
                                    sdf_samples_map_z = sugar.get_points_depth_in_depth_map(fov_camera, depth,
                                                                                            sdf_samples_in_camera_space[proj_mask])
                                    sdf_estimation = sdf_samples_map_z - sdf_samples_z[proj_mask]

                                    if not sample_only_in_gaussians_close_to_surface:  # not False
                                        raise NotImplementedError("Not implemented yet.")

                                    with torch.no_grad():
                                        if normalize_by_sdf_std:
                                            sdf_sample_std = gaussian_standard_deviations[sdf_gaussian_idx][proj_mask]
                                        else:
                                            sdf_sample_std = sugar.get_cameras_spatial_extent() / 10.

                                    if use_sdf_estimation_loss:  # True
                                        if sdf_estimation_mode == 'sdf':
                                            sdf_values = fields['sdf'][proj_mask]
                                            if squared_sdf_estimation_loss:
                                                sdf_estimation_loss = ((sdf_values - sdf_estimation.abs()) / sdf_sample_std).pow(2)
                                            else:
                                                sdf_estimation_loss = (sdf_values - sdf_estimation.abs()).abs() / sdf_sample_std
                                            Lsdf = sdf_estimation_factor * sdf_estimation_loss.clamp(
                                                max=10. * sugar.get_cameras_spatial_extent()).mean()
                                            losses['Lsdf'] = Lsdf
                                            loss = loss + Lsdf
                                        elif sdf_estimation_mode == 'density':
                                            beta = fields['beta'][proj_mask]
                                            densities = fields['density'][proj_mask]
                                            target_densities = torch.exp(-0.5 * sdf_estimation.pow(2) / beta.pow(2))
                                            if squared_sdf_estimation_loss:
                                                sdf_estimation_loss = ((densities - target_densities)).pow(2)
                                            else:
                                                sdf_estimation_loss = (densities - target_densities).abs()
                                            Ldensity = sdf_estimation_factor * sdf_estimation_loss.mean()
                                            losses['Ldensity'] = Ldensity
                                            loss = loss + Ldensity
                                        else:
                                            raise ValueError(f"Unknown sdf_estimation_mode: {sdf_estimation_mode}")

                                    if enforce_samples_to_be_on_surface:  # False
                                        if squared_samples_on_surface_loss:
                                            samples_on_surface_loss = (sdf_estimation / sdf_sample_std).pow(2)
                                        else:
                                            samples_on_surface_loss = sdf_estimation.abs() / sdf_sample_std
                                        Less = samples_on_surface_factor * samples_on_surface_loss.clamp(
                                            max=10. * sugar.get_cameras_spatial_extent()).mean()
                                        losses['Less'] = Less
                                        loss = loss + Less

                                if use_sdf_better_normal_loss and (iteration > start_sdf_better_normal_from):

                                    closest_gaussians_idx = sugar.knn_idx[sdf_gaussian_idx]
                                    # Compute minimum scaling
                                    closest_min_scaling = sugar.scaling.min(dim=-1)[0][closest_gaussians_idx].detach().view(
                                        len(sdf_samples), -1)

                                    # Compute normals and flip their sign if needed
                                    closest_gaussian_normals = sugar.get_normals(estimate_from_points=False)[closest_gaussians_idx]
                                    samples_gaussian_normals = sugar.get_normals(estimate_from_points=False)[sdf_gaussian_idx]
                                    closest_gaussian_normals = closest_gaussian_normals * torch.sign(
                                        (closest_gaussian_normals * samples_gaussian_normals[:, None]).sum(dim=-1, keepdim=True)
                                    ).detach()

                                    # Compute weights for normal regularization, based on the gradient of the sdf
                                    closest_gaussian_opacities = fields[
                                        'closest_gaussian_opacities'].detach()  # Shape is (n_samples, n_neighbors)
                                    normal_weights = ((sdf_samples[:, None] - sugar.points[
                                        closest_gaussians_idx]) * closest_gaussian_normals).sum(
                                        dim=-1).abs()  # Shape is (n_samples, n_neighbors)
                                    if sdf_better_normal_gradient_through_normal_only:
                                        normal_weights = normal_weights.detach()
                                    normal_weights = closest_gaussian_opacities * normal_weights / closest_min_scaling.clamp(
                                        min=1e-6) ** 2  # Shape is (n_samples, n_neighbors)

                                    # The weights should have a sum of 1 because of the eikonal constraint
                                    normal_weights_sum = normal_weights.sum(dim=-1).detach()  # Shape is (n_samples,)
                                    normal_weights = normal_weights / normal_weights_sum.unsqueeze(-1).clamp(
                                        min=1e-6)  # Shape is (n_samples, n_neighbors)

                                    # Compute regularization loss
                                    sdf_better_normal_loss = (
                                            samples_gaussian_normals - (normal_weights[..., None] * closest_gaussian_normals).sum(
                                        dim=-2)
                                    ).pow(2).sum(dim=-1)  # Shape is (n_samples,)
                                    Lsbn = sdf_better_normal_factor * sdf_better_normal_loss.mean()
                                    losses['Lsbn'] = Lsbn
                                    loss = loss + Lsbn
                            else:
                                CONSOLE.log("WARNING: No gaussians available for sampling.")

                # Update parameters
                loss = loss / opt.batch_size
                loss.backward()
                losses['loss'] = loss.item()

                # batch dict used for densification
                if opt.batch_size > 1:
                    points_grad = viewspace_points.grad[:sugar.n_st_points]
                    batch_point_grad.append(torch.norm(points_grad[:, :2], dim=-1))
                    batch_radii.append(radii[:sugar.n_st_points:])
                    batch_visibility_filter.append(visibility_filter[:sugar.n_st_points])

                    dy_points_grad = viewspace_points.grad[sugar.n_st_points:]
                    batch_dy_point_grad.append(torch.norm(dy_points_grad[:, :2], dim=-1))
                    batch_dy_radii.append(radii[sugar.n_st_points:])
                    batch_dy_visibility_filter.append(visibility_filter[sugar.n_st_points:])

            if opt.batch_size > 1:
                # compute batch grad
                visibility_count = torch.stack(batch_visibility_filter, 1).sum(1)
                visibility_filter = visibility_count > 0

                radii = torch.stack(batch_radii, 1).max(1)[0]

                batch_viewspace_point_grad = torch.stack(batch_point_grad, 1).sum(1)
                batch_viewspace_point_grad[visibility_filter] = batch_viewspace_point_grad[visibility_filter] * opt.batch_size / visibility_count[visibility_filter]
                batch_viewspace_point_grad = batch_viewspace_point_grad.unsqueeze(1)

                dy_visibility_count = torch.stack(batch_dy_visibility_filter, 1).sum(1)
                dy_visibility_filter = dy_visibility_count > 0

                dy_radii = torch.stack(batch_dy_radii, 1).max(1)[0]

                batch_viewspace_dy_point_grad = torch.stack(batch_dy_point_grad, 1).sum(1)
                batch_viewspace_dy_point_grad[dy_visibility_filter] = batch_viewspace_dy_point_grad[dy_visibility_filter] * opt.batch_size / dy_visibility_count[dy_visibility_filter]
                batch_viewspace_dy_point_grad = batch_viewspace_dy_point_grad.unsqueeze(1)

            with torch.no_grad():
                # logger
                test_psnr, avg_psnr = logger_eval(args.logger, logger, iteration, losses, None, save_milestones,
                                                  training_dataset, nerfmodel.test_cam_dataset, sugar, sugar.render_image_3d_gaussian_rasterizer,
                                                  render_canonical=render_canonical, pred_st_color=pred_st_color)

                # Print loss
                train_losses.append(loss.detach().item())
                # if iteration % 2 == 0:
                progress.update(progress_task, advance=1, description=f"Iteration={iteration}, loss: {loss.item():>6f}, l1: {L1.item():>6f}, Lssim: {Lssim.item():>6f}")

                # Save model
                if iteration in save_milestones:
                    if test_psnr >= best_psnr:
                        best_psnr = test_psnr
                        CONSOLE.print("[ITER {}] Saving best checkpoint".format(iteration))
                        model_path = os.path.join(sugar_checkpoint_path, f'best.pt')
                        sugar.save_model(path=model_path, iteration=iteration)
                    else:
                        if avg_psnr >= best_avg_psnr:
                            best_avg_psnr = avg_psnr
                            CONSOLE.print("[ITER {}] Saving best avg checkpoint".format(iteration))
                            model_path = os.path.join(sugar_checkpoint_path, f'best_avg.pt')
                            sugar.save_model(path=model_path, iteration=iteration)
                if iteration in save_iteration:
                    model_path = os.path.join(sugar_checkpoint_path, f'iteration_{iteration}.pt')
                    sugar.save_model(path=model_path, iteration=iteration, optimizer_state_dict=optimizer.state_dict())

            # Densification
            with torch.no_grad():
                if iteration < densify_until_iter:
                    if opt.batch_size == 1:
                        gaussian_densifier.update_densification_stats(viewspace_points, radii[:sugar.n_st_points], visibility_filter[:sugar.n_st_points])
                        gaussian_densifier.update_dy_densification_stats(viewspace_points, radii[sugar.n_st_points:],
                                                                         visibility_filter[sugar.n_st_points:])
                    else:
                        gaussian_densifier.max_radii2D[visibility_filter] = torch.max(gaussian_densifier.max_radii2D[visibility_filter],
                                                                                      radii[visibility_filter])
                        gaussian_densifier.update_densification_stats_grad(batch_viewspace_point_grad, visibility_filter)

                        gaussian_densifier.dy_max_radii2D[dy_visibility_filter] = torch.max(gaussian_densifier.dy_max_radii2D[dy_visibility_filter],
                                                                                      dy_radii[dy_visibility_filter])
                        gaussian_densifier.update_dy_densification_stats_grad(batch_viewspace_dy_point_grad, dy_visibility_filter)

                    if iteration > densify_from_iter and iteration % densification_interval == 0:
                        # size_threshold = 20 if iteration > opacity_reset_interval else None
                        dy_num_thre = 200_000
                        gaussian_densifier.densify_and_prune(dy_num_thre, densify_grad_threshold, prune_opacity_threshold,
                                                             cameras_spatial_extent)

                        gaussian_densifier.progressive_decrease_opacity()
                        gaussian_densifier.progressive_decrease_dy_opacity()

                        if regularize and (iteration > regularize_from) and (iteration >= start_reset_neighbors_from):
                            sugar.reset_neighbors()  # update neighbor

                # Prune low-opacity gaussians for optimizing triangles
                if iteration > 7000 and iteration % prune_low_opacity_gaussians_interval == 0:
                    prune_mask = gaussian_densifier.prune_st_opacity(prune_hard_opacity_threshold)
                    gaussian_densifier.prune_st_points(prune_mask)
                    # prune_mask = gaussian_densifier.prune_dy_opacity(prune_hard_opacity_threshold)
                    # gaussian_densifier.prune_dy_points(prune_mask)
                    CONSOLE.print(f'[INFO] Pruning finished: {sugar.n_st_points} st gaussians left ')

                    if regularize and iteration >= start_reset_neighbors_from:
                        sugar.reset_neighbors()

                    torch.cuda.empty_cache()

            # Optimization step
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            # with torch.no_grad():
            #     sugar._trbf_scale.data = torch.clamp(sugar._trbf_scale.data, min=0.00001)

            if iteration >= num_iterations:
                progress.stop()
                sys.exit(0)


def sd_decouple_sugar_trainer(args):
    # ====================Parameters====================
    opt = args.opt

    # Regularization
    dynamic_mask_regularization = True
    hexplane = True if opt.deformation_method == 'hex' else False
    enforce_entropy_regularization = True
    if enforce_entropy_regularization:
        start_entropy_regularization_from = 14000  # 7000
        end_entropy_regularization_at = 30_000  # 9000
        entropy_regularization_factor = 0.1

    regularize_sdf = True
    if regularize_sdf:
        beta_mode = 'average'  # 'learnable', 'average' or 'weighted_average'

        start_sdf_regularization_from = start_entropy_regularization_from + 2000  # 9000

        use_sdf_estimation_loss = True
        enforce_samples_to_be_on_surface = False
        if use_sdf_estimation_loss or enforce_samples_to_be_on_surface:
            sdf_estimation_mode = 'sdf'  # 'sdf' or 'density'
            # sdf_estimation_factor = 0.2  # 0.1 or 0.2?
            samples_on_surface_factor = 0.2  # 0.05

            squared_sdf_estimation_loss = False
            squared_samples_on_surface_loss = False

            normalize_by_sdf_std = False

            start_sdf_estimation_from = start_sdf_regularization_from

            sample_only_in_gaussians_close_to_surface = True
            close_gaussian_threshold = 2.  # 2.

            backpropagate_gradients_through_depth = True  # True

        density_factor = 1. / 16.  # Should be equal to 1. / regularity_knn
        if (use_sdf_estimation_loss or enforce_samples_to_be_on_surface) and sdf_estimation_mode == 'density':
            density_factor = 1.

        use_sdf_better_normal_loss = True
        if use_sdf_better_normal_loss:
            start_sdf_better_normal_from = start_sdf_regularization_from
            # sdf_better_normal_factor = 0.2  # 0.1 or 0.2?
            sdf_better_normal_gradient_through_normal_only = True

        density_threshold = 1.  # 0.5 * density_factor
        n_samples_for_sdf_regularization = 300_000  # 300_000  1_000_000
        sdf_sampling_scale_factor = 1.5
        sdf_sampling_proportional_to_volume = False
    else:
        beta_mode = None

    if regularize_sdf:
        regularize = True
        regularity_knn = 16  # 16
        regularity_samples = -1  # Retry with 1000, 10000
        reset_neighbors_every = 500  # 500 until now
        regularize_from = start_sdf_regularization_from  # 0 until now
        start_reset_neighbors_from = regularize_from + 1  # 0 until now (should be equal to regularize_from + 1?)
    else:
        regularize = False
        regularity_knn = 0

    # not bind_to_surface_mesh in this stage
    o3d_mesh = None

    # Opacity management
    prune_low_opacity_gaussians_interval = 2000
    prune_hard_opacity_threshold = 0.5

    # parameters from config file
    sdf_estimation_factor = args.estimation_factor
    sdf_better_normal_factor = args.normal_factor
    dymodelparams = args.DyModelParams
    dyoptimizationparams = args.DyOptimizationParams
    dypipelineparams = args.DyPipelineParams

    #
    # num_iterations = dyoptimizationparams.iterations
    num_iterations = 30_000
    if enforce_entropy_regularization:
        end_entropy_regularization_at = num_iterations
    # -----Log and save-----
    save_milestones = [i for i in range(0, num_iterations+1, 500)]
    save_iteration = [16500, 18000]

    # Densifier and pruning
    densify_from_iter = dyoptimizationparams.densify_from_iter  # 100
    # densify_until_iter = dyoptimizationparams.densify_until_iter  # 15_000
    densify_until_iter = start_sdf_regularization_from

    densification_interval = dyoptimizationparams.densification_interval  # 100
    opacity_reset_interval = dyoptimizationparams.opacity_reset_interval  # 3000
    densify_grad_threshold = dyoptimizationparams.densify_grad_threshold  # 0.0002
    prune_opacity_threshold = dyoptimizationparams.thresh_opa_prune  # 0.005
    # ====================End of parameters====================

    opt.output_dir = os.path.join(opt.output_dir, "sd_gs", opt.model_path.split("/")[-1])

    # Creates save directory if it does not exist
    sugar_checkpoint_path = f'estimXX_sdfnormYY_all'.replace(
        'XX', str(sdf_estimation_factor).replace('.', '')
    ).replace('YY', str(sdf_better_normal_factor).replace('.', ''))
    os.makedirs(opt.output_dir, exist_ok=True)
    sugar_checkpoint_path = create_dir(opt.output_dir, sugar_checkpoint_path)
    os.makedirs(sugar_checkpoint_path, exist_ok=True)

    CONSOLE.print("-----Parsed parameters-----")
    CONSOLE.print("Source path:", )
    CONSOLE.print("Gaussian Splatting checkpoint path:", opt.model_path)
    CONSOLE.print("SUGAR checkpoint path:", sugar_checkpoint_path)
    CONSOLE.print("---------------------------")

    # ====================Load NeRF model and training data====================
    # -----Model parameters-----
    initialize_from_trained_3dgs = not dymodelparams.init_from_pcd
    sh_warmup = dymodelparams.init_from_pcd

    # Load dataset and 4dsh gaussian model
    CONSOLE.print(f"\nLoading config {opt.model_path}...")
    nerfmodel = FourDSHGaussianSplattingWrapper(
        source_path=opt.source_path,
        output_path=opt.model_path,
        pipeline=opt.rdpip,
        model_params=dymodelparams,
        pipeline_params=dypipelineparams,
        opt_params=dyoptimizationparams,
        time_ordered=False,
        duration=opt.time_duration,
        rot_4d=opt.rot_4d,
        force_sh_3d=opt.force_sh_3d,
        num_pts=opt.num_pts,
        num_pts_ratio=opt.num_pts_ratio,
        )

    CONSOLE.print(f'{len(nerfmodel.train_cam_dataset)} training images detected.')

    CONSOLE.print(f'\n Camera resolution scaled to '
          f'{nerfmodel.image_height} x {nerfmodel.image_width}'
    )

    if args.exp_name is not None:
        checkpoint_path = os.path.join(opt.output_dir, args.exp_name, f'iteration_{args.iteration_to_load}.pt')
        assert os.path.exists(checkpoint_path), f"the checkpoint not found in {checkpoint_path}"
        CONSOLE.print(f"loaded checkpoint from {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location='cuda')
        state_dict = checkpoint['state_dict']
        pre_iteration = checkpoint['iteration']
        optimizer_state = checkpoint['optimizer_state_dict']
        points = state_dict['_points'].float().cuda()
        dy_points = state_dict['_dy_points'].float().cuda()
        features_dc = SH2RGB(state_dict['_features_dc'].squeeze(dim=1)).float()
        dy_colors = SH2RGB(state_dict['_dy_features_dc'].squeeze(dim=1)).float()
    else:
        CONSOLE.print("Initializing model from colmap point cloud")
        points = torch.tensor(np.asarray(nerfmodel.pcd.points)).float().cuda()
        features_dc = torch.tensor(np.asarray(nerfmodel.pcd.colors)).float()
        dy_points = None
        dy_colors = None
        if nerfmodel.random_pcd is not None:
            dy_points = torch.tensor(np.asarray(nerfmodel.random_pcd.points)).float().cuda()
            dy_colors = torch.tensor(np.asarray(nerfmodel.random_pcd.colors)).float()

    # ====================Initialize SuGaR model====================
    # Construct SuGaR model
    sugar = SD_polymlp(
        nerfmodel=nerfmodel,
        rgbfunction=opt.rgbfunction,
        pipeline=opt.rdpip,
        points=points,
        colors=features_dc,
        time_duration=opt.time_duration,
        deformation_method=opt.deformation_method,
        dy_colors=dy_colors,
        dy_points=dy_points,
        initialize=True,
        sh_levels=3,
        learnable_positions=True,
        triangle_scale=1,
        keep_track_of_knn=regularize,
        knn_to_track=regularity_knn,
        freeze_gaussians=False,
        surface_mesh_to_bind=o3d_mesh,
        surface_mesh_thickness=None,
        learn_surface_mesh_positions=True,
        learn_surface_mesh_opacity=True,
        learn_surface_mesh_scales=True,
        n_gaussians_per_surface_triangle=1,
    )

    if hexplane:
        xyz_max = nerfmodel.pcd.points.max(axis=0)
        xyz_min = nerfmodel.pcd.points.min(axis=0)
        sugar.dy_gs_predictor.deformation.deformation_net.set_aabb(xyz_max, xyz_min)
        # sugar.rgbdecoder.deformation.deformation_net.set_aabb(xyz_max, xyz_min)

    if args.exp_name is not None:
        sugar.load_state_dict(state_dict, strict=True)
        sugar.active_sh_level = 3

    CONSOLE.print(f'\nSuGaR model has been initialized.')
    CONSOLE.print(f'Checkpoints will be saved in {sugar_checkpoint_path}')

    torch.cuda.empty_cache()

    # ====================Initialize optimizer====================
    opt_params = OptimizationParams(dyoptimizationparams)

    cameras_spatial_extent = sugar.get_cameras_spatial_extent()
    optimizer = PNDGaussianOptimizer(sugar, opt_params, spatial_lr_scale=cameras_spatial_extent)
    if args.exp_name is not None:
        optimizer.load_state_dict(optimizer_state)
    CONSOLE.print("Optimizer initialized.")

    # ====================Initialize densifier====================
    gaussian_densifier = SD_PolyDensifier(
        sugar_model=sugar,
        sugar_optimizer=optimizer,
        grad_threshold=densify_grad_threshold,
        min_opacity=prune_opacity_threshold,
        max_screen_size=20,
        scene_extent=cameras_spatial_extent,
        percent_dense=dyoptimizationparams.percent_dense,
        )
    CONSOLE.print("Densifier initialized.")

    # ====================Create dataloader====================
    training_dataset = nerfmodel.train_cam_dataset
    training_dataloader = DataLoader(training_dataset, batch_size=opt.batch_size, shuffle=True, num_workers=4,
                                     collate_fn=lambda x: x, pin_memory=False, drop_last=True)

    # ====================Start training====================
    # logger setup
    # args.logger = 'none'
    if args.logger == 'wandb':
        import wandb
        wandb.init(project="3dgs_sd_sugar", name='all')
        logger = wandb
    elif args.logger == 'tb':
        from torch.utils.tensorboard import SummaryWriter
        logger = SummaryWriter(sugar_checkpoint_path)
    else:
        CONSOLE.print("Logger not available: not logging progress")
        logger = None

    sugar.train()

    train_losses = []

    progress = Progress(
        console=CONSOLE
    )
    progress_task = progress.add_task(description="Training", total=num_iterations)
    progress.start()

    best_psnr = 0.0
    best_avg_psnr = 0.0

    iteration = 0
    render_canonical = True
    pred_st_color = False
    start_dynamic = 1501
    if args.exp_name is not None:
        iteration = pre_iteration
        render_canonical = False
        # pred_st_color = True
        dynamic_mask_regularization = False

    for epoch in range(9_999_999):
        # batch training
        for data in training_dataloader:
            iteration += 1

            if iteration >= start_dynamic:
                render_canonical = False
                # pred_st_color = True
                # torch.cuda.empty_cache()

            if iteration == 6000:
                dynamic_mask_regularization = False
                # pred_st_color = True

            # Update learning rates
            optimizer.update_learning_rate(iteration)

            # Every 1000 its we increase the levels of SH up to a maximum degree
            if not initialize_from_trained_3dgs and (iteration % dyoptimizationparams.sh_increase_interval == 0):
                sugar.oneupSHdegree()

            batch_point_grad, batch_visibility_filter, batch_radii = [], [], []
            batch_dy_point_grad, batch_dy_visibility_filter, batch_dy_radii = [], [], []

            # We iterate per image in batch
            for i in range(opt.batch_size):
                gt_image, gs_camera, p3d_camera = data[i]
                gt_image = gt_image.cuda()
                gs_camera = gs_camera.cuda()
                p3d_camera = p3d_camera.cuda()

                outputs = sugar.render_image_3d_gaussian_rasterizer(
                    nerf_camera=gs_camera,
                    p3d_camera=p3d_camera,
                    time_idx=None,
                    iteration=iteration,
                    verbose=False,
                    bg_color_channel=None,
                    pred_st_color=pred_st_color,
                    render_canonical=render_canonical,
                    render_static_only=False,
                    render_dynamic_only=False,
                    return_2d_radii=True,
                    return_opacities=enforce_entropy_regularization,
                    return_dynamic_gs=not render_canonical,
                )

                pred_rgb = outputs['image']
                radii = outputs['radii']
                visibility_filter = outputs['visibility_filter']
                viewspace_points = outputs['viewspace_points']

                # Compute loss
                L1 = l1_loss(pred_rgb, gt_image)
                Lssim = 1.0 - ssim(pred_rgb, gt_image)
                loss = (1.0 - dyoptimizationparams.lambda_dssim) * L1 + dyoptimizationparams.lambda_dssim * Lssim

                # dynamic loss
                mask = gs_camera.dynamic_mask
                mask = mask.unsqueeze(0).repeat(3, 1, 1)
                dyL1 = l1_loss_mask(pred_rgb * mask, gt_image * mask, mask)
                loss = loss + dyL1

                # loss dict used for logger
                losses = {'L1': L1.item(), 'Lssim': Lssim.item(), 'Lrgb': loss.item(), 'dyL1': dyL1.item()}

                # regularize hexplane
                if hexplane and not render_canonical:
                    tv_loss = sugar.dy_gs_predictor.deformation.compute_regulation(plane_tv_weight=0.0002, time_smoothness_weight=0.001, l1_time_planes_weight=0.0001)
                    losses['Ltv'] = tv_loss
                    loss = loss + tv_loss

                # regularize transmittance work with progressive_decrease_opacity()
                if densify_from_iter < iteration < densify_until_iter:
                    residual_transmittance = 1.0 - outputs['alpha']
                    Ltransmittance = 0.1 * residual_transmittance.mean()
                    losses['Ltransmittance'] = Ltransmittance
                    loss = loss + Ltransmittance

                if enforce_entropy_regularization and start_entropy_regularization_from < iteration < end_entropy_regularization_at:
                    if iteration == start_entropy_regularization_from + 1:
                        CONSOLE.print("[INFO] Starting entropy regularization.")
                    st_visibility_filter = visibility_filter[:sugar.n_st_points]
                    vis_opacities = sugar.strengths[st_visibility_filter]
                    Lentropy = entropy_regularization_factor * (
                            - vis_opacities * torch.log(vis_opacities + 1e-10)
                            - (1 - vis_opacities) * torch.log(1 - vis_opacities + 1e-10)).mean()
                    losses['Lentropy'] = Lentropy
                    loss = loss + Lentropy

                # if iteration > 2000_000:
                if iteration > 2000:
                    # size_mask = sugar.dy_scaling.max(dim=1).values > 0.1 * cameras_spatial_extent
                    # if size_mask.sum() > 0:
                    #     dy_scale = 0.1 * (sugar.dy_scaling[size_mask].max(dim=1).values - 0.1 * cameras_spatial_extent).mean()
                    #     losses['Lscale'] = dy_scale
                    #     loss = loss + dy_scale
                    # size_mask = outputs['dy_scales'].max(dim=1).values > 0.1 * cameras_spatial_extent
                    # if size_mask.sum() > 0:
                    #     dy_scale = 0.1 * (outputs['dy_scales'][size_mask].max(dim=1).values - 0.1 * cameras_spatial_extent).mean()
                    #     losses['Lscale'] = dy_scale
                    #     loss = loss + dy_scale

                    st_size_mask = sugar.scaling.max(dim=1).values > 0.1 * cameras_spatial_extent
                    if st_size_mask.sum() > 0:
                        st_scale = 0.1 * (sugar.scaling[st_size_mask].max(dim=1).values - 0.1 * cameras_spatial_extent).mean()
                        if 'Lscale' not in losses.keys():
                            losses['Lscale'] = st_scale
                        else:
                            losses['Lscale'] += st_scale
                        loss = loss + st_scale

                # let dynamic area to 0 in static gaussian
                if dynamic_mask_regularization and (iteration < 500):
                    st_render = sugar.render_image_3d_gaussian_rasterizer(
                        nerf_camera=gs_camera,
                        p3d_camera=p3d_camera,
                        time_idx=None,
                        iteration=iteration,
                        render_static_only=True,
                        bg_color_channel=None,
                        render_canonical=render_canonical,
                        return_opacities=True,
                    )
                    st_rgb = st_render['image']
                    st_dy_rgb = st_rgb * mask
                    Lst = torch.sum(st_dy_rgb) / torch.sum(mask)
                    losses['Ldy_st'] = Lst
                    loss = loss + Lst

                # let static area to 0 in dynamic gaussian
                #  or (iteration % 1000 > 900)
                if dynamic_mask_regularization and ((500 < iteration < 1000)):
                    dy_render = sugar.render_image_3d_gaussian_rasterizer(
                        nerf_camera=gs_camera,
                        p3d_camera=p3d_camera,
                        time_idx=None,
                        iteration=iteration,
                        render_dynamic_only=True,
                        bg_color_channel=None,
                        render_canonical=render_canonical,
                        return_opacities=True,
                    )
                    dy_rgb = dy_render['image']
                    dy_st_rgb = dy_rgb * ~mask
                    Ldy = torch.sum(dy_st_rgb) / torch.sum(~mask)
                    losses['Ldy_st'] = Ldy
                    loss = loss + Ldy

                if iteration > 1000 and (100 < iteration % 1000 < 200):
                    st_render = sugar.render_image_3d_gaussian_rasterizer(
                        nerf_camera=gs_camera,
                        p3d_camera=p3d_camera,
                        time_idx=None,
                        iteration=iteration,
                        render_static_only=True,
                        bg_color_channel=None,
                        render_canonical=render_canonical,
                        return_opacities=True,
                    )
                    st_rgb = st_render['image']
                    st_st_rgb = st_rgb * ~mask
                    Lstst = l1_loss_mask(st_st_rgb * ~mask, gt_image * ~mask, ~mask)
                    losses['Lstst'] = Lstst
                    loss = loss + Lstst

                # sdf regularization
                if regularize:
                    if iteration > regularize_from:
                        if (iteration >= start_reset_neighbors_from) and (
                                (iteration == regularize_from + 1) or (iteration % reset_neighbors_every == 0)):
                            sugar.reset_neighbors()

                        if iteration > start_sdf_regularization_from:
                            if iteration == start_sdf_regularization_from + 1:
                                best_psnr = 0.0
                                best_avg_psnr = 0.0
                                CONSOLE.print("[INFO] Starting SDF regularization.")

                            sampling_mask = visibility_filter[:sugar.n_st_points]

                            if (use_sdf_estimation_loss or enforce_samples_to_be_on_surface) and iteration > start_sdf_estimation_from:

                                fov_camera = p3d_camera

                                # Render a depth map using gaussian splatting
                                if backpropagate_gradients_through_depth:
                                    depth = outputs['depth'].transpose(0, 1).transpose(1, 2)
                                    depth = depth[..., 0]
                                else:
                                    with torch.no_grad():
                                        depth = outputs['depth'].transpose(0, 1).transpose(1, 2)
                                        depth = depth[..., 0]

                            # If needed, compute which gaussians are close to the surface in the depth map.
                            # Then, we sample points only in these gaussians.
                            # TODO: Compute projections only for gaussians in visibility filter.
                            # TODO: Is the torch.no_grad() a good idea?
                            if sample_only_in_gaussians_close_to_surface:
                                with torch.no_grad():
                                    gaussian_to_camera = torch.nn.functional.normalize(fov_camera.get_camera_center() - sugar.points, dim=-1)
                                    gaussian_centers_in_camera_space = fov_camera.get_world_to_view_transform().transform_points(sugar.points)

                                    gaussian_centers_z = gaussian_centers_in_camera_space[..., 2] + 0.
                                    gaussian_centers_map_z = sugar.get_points_depth_in_depth_map(fov_camera, depth,
                                                                                                 gaussian_centers_in_camera_space)

                                    gaussian_standard_deviations = (
                                            sugar.scaling * quaternion_apply(quaternion_invert(sugar.quaternions), gaussian_to_camera)
                                    ).norm(dim=-1)

                                    gaussians_close_to_surface = (gaussian_centers_map_z - gaussian_centers_z).abs() < close_gaussian_threshold * gaussian_standard_deviations
                                    sampling_mask = sampling_mask * gaussians_close_to_surface

                            n_gaussians_in_sampling = sampling_mask.sum()
                            if n_gaussians_in_sampling > 0:
                                n_samples = n_samples_for_sdf_regularization
                                if n_samples > sugar.n_st_points:
                                    n_samples = sugar.n_st_points

                                sdf_samples, sdf_gaussian_idx = sugar.sample_points_in_gaussians(
                                    num_samples=n_samples,
                                    sampling_scale_factor=sdf_sampling_scale_factor,  # 1.5
                                    mask=sampling_mask,
                                    probabilities_proportional_to_volume=sdf_sampling_proportional_to_volume,  # False
                                )

                                if use_sdf_estimation_loss or use_sdf_better_normal_loss:  # True
                                    fields = sugar.get_field_values(
                                        sdf_samples, sdf_gaussian_idx,
                                        return_sdf=(use_sdf_estimation_loss or enforce_samples_to_be_on_surface) and (
                                                sdf_estimation_mode == 'sdf') and iteration > start_sdf_estimation_from,
                                        density_threshold=density_threshold,
                                        density_factor=density_factor,
                                        return_sdf_grad=False,
                                        sdf_grad_max_value=10.,
                                        return_closest_gaussian_opacities=use_sdf_better_normal_loss and iteration > start_sdf_better_normal_from,
                                        return_beta=(use_sdf_estimation_loss or enforce_samples_to_be_on_surface) and (
                                                sdf_estimation_mode == 'density') and iteration > start_sdf_estimation_from,
                                    )

                                if (use_sdf_estimation_loss or enforce_samples_to_be_on_surface) and iteration > start_sdf_estimation_from:
                                    # Compute the depth of the points in the gaussians
                                    sdf_samples_in_camera_space = fov_camera.get_world_to_view_transform().transform_points(sdf_samples)
                                    sdf_samples_z = sdf_samples_in_camera_space[..., 2] + 0.
                                    proj_mask = sdf_samples_z > fov_camera.znear
                                    sdf_samples_map_z = sugar.get_points_depth_in_depth_map(fov_camera, depth,
                                                                                            sdf_samples_in_camera_space[proj_mask])
                                    sdf_estimation = sdf_samples_map_z - sdf_samples_z[proj_mask]

                                    if not sample_only_in_gaussians_close_to_surface:  # not False
                                        raise NotImplementedError("Not implemented yet.")

                                    with torch.no_grad():
                                        if normalize_by_sdf_std:
                                            sdf_sample_std = gaussian_standard_deviations[sdf_gaussian_idx][proj_mask]
                                        else:
                                            sdf_sample_std = sugar.get_cameras_spatial_extent() / 10.

                                    if use_sdf_estimation_loss:  # True
                                        if sdf_estimation_mode == 'sdf':
                                            sdf_values = fields['sdf'][proj_mask]
                                            if squared_sdf_estimation_loss:
                                                sdf_estimation_loss = ((sdf_values - sdf_estimation.abs()) / sdf_sample_std).pow(2)
                                            else:
                                                sdf_estimation_loss = (sdf_values - sdf_estimation.abs()).abs() / sdf_sample_std
                                            Lsdf = sdf_estimation_factor * sdf_estimation_loss.clamp(
                                                max=10. * sugar.get_cameras_spatial_extent()).mean()
                                            losses['Lsdf'] = Lsdf
                                            loss = loss + Lsdf
                                        elif sdf_estimation_mode == 'density':
                                            beta = fields['beta'][proj_mask]
                                            densities = fields['density'][proj_mask]
                                            target_densities = torch.exp(-0.5 * sdf_estimation.pow(2) / beta.pow(2))
                                            if squared_sdf_estimation_loss:
                                                sdf_estimation_loss = ((densities - target_densities)).pow(2)
                                            else:
                                                sdf_estimation_loss = (densities - target_densities).abs()
                                            Ldensity = sdf_estimation_factor * sdf_estimation_loss.mean()
                                            losses['Ldensity'] = Ldensity
                                            loss = loss + Ldensity
                                        else:
                                            raise ValueError(f"Unknown sdf_estimation_mode: {sdf_estimation_mode}")

                                    if enforce_samples_to_be_on_surface:  # False
                                        if squared_samples_on_surface_loss:
                                            samples_on_surface_loss = (sdf_estimation / sdf_sample_std).pow(2)
                                        else:
                                            samples_on_surface_loss = sdf_estimation.abs() / sdf_sample_std
                                        Less = samples_on_surface_factor * samples_on_surface_loss.clamp(
                                            max=10. * sugar.get_cameras_spatial_extent()).mean()
                                        losses['Less'] = Less
                                        loss = loss + Less

                                if use_sdf_better_normal_loss and (iteration > start_sdf_better_normal_from):

                                    closest_gaussians_idx = sugar.knn_idx[sdf_gaussian_idx]
                                    # Compute minimum scaling
                                    closest_min_scaling = sugar.scaling.min(dim=-1)[0][closest_gaussians_idx].detach().view(
                                        len(sdf_samples), -1)

                                    # Compute normals and flip their sign if needed
                                    closest_gaussian_normals = sugar.get_normals(estimate_from_points=False)[closest_gaussians_idx]
                                    samples_gaussian_normals = sugar.get_normals(estimate_from_points=False)[sdf_gaussian_idx]
                                    closest_gaussian_normals = closest_gaussian_normals * torch.sign(
                                        (closest_gaussian_normals * samples_gaussian_normals[:, None]).sum(dim=-1, keepdim=True)
                                    ).detach()

                                    # Compute weights for normal regularization, based on the gradient of the sdf
                                    closest_gaussian_opacities = fields[
                                        'closest_gaussian_opacities'].detach()  # Shape is (n_samples, n_neighbors)
                                    normal_weights = ((sdf_samples[:, None] - sugar.points[
                                        closest_gaussians_idx]) * closest_gaussian_normals).sum(
                                        dim=-1).abs()  # Shape is (n_samples, n_neighbors)
                                    if sdf_better_normal_gradient_through_normal_only:
                                        normal_weights = normal_weights.detach()
                                    normal_weights = closest_gaussian_opacities * normal_weights / closest_min_scaling.clamp(
                                        min=1e-6) ** 2  # Shape is (n_samples, n_neighbors)

                                    # The weights should have a sum of 1 because of the eikonal constraint
                                    normal_weights_sum = normal_weights.sum(dim=-1).detach()  # Shape is (n_samples,)
                                    normal_weights = normal_weights / normal_weights_sum.unsqueeze(-1).clamp(
                                        min=1e-6)  # Shape is (n_samples, n_neighbors)

                                    # Compute regularization loss
                                    sdf_better_normal_loss = (
                                            samples_gaussian_normals - (normal_weights[..., None] * closest_gaussian_normals).sum(
                                        dim=-2)
                                    ).pow(2).sum(dim=-1)  # Shape is (n_samples,)
                                    Lsbn = sdf_better_normal_factor * sdf_better_normal_loss.mean()
                                    losses['Lsbn'] = Lsbn
                                    loss = loss + Lsbn
                            else:
                                CONSOLE.log("WARNING: No gaussians available for sampling.")

                # Update parameters
                loss = loss / opt.batch_size
                loss.backward()
                losses['loss'] = loss.item()

                # batch dict used for densification
                if opt.batch_size > 1:
                    points_grad = viewspace_points.grad[:sugar.n_st_points]
                    batch_point_grad.append(torch.norm(points_grad[:, :2], dim=-1))
                    batch_radii.append(radii[:sugar.n_st_points:])
                    batch_visibility_filter.append(visibility_filter[:sugar.n_st_points])

                    dy_points_grad = viewspace_points.grad[sugar.n_st_points:]
                    batch_dy_point_grad.append(torch.norm(dy_points_grad[:, :2], dim=-1))
                    batch_dy_radii.append(radii[sugar.n_st_points:])
                    batch_dy_visibility_filter.append(visibility_filter[sugar.n_st_points:])

            if opt.batch_size > 1:
                # compute batch grad
                visibility_count = torch.stack(batch_visibility_filter, 1).sum(1)
                visibility_filter = visibility_count > 0

                radii = torch.stack(batch_radii, 1).max(1)[0]

                batch_viewspace_point_grad = torch.stack(batch_point_grad, 1).sum(1)
                batch_viewspace_point_grad[visibility_filter] = batch_viewspace_point_grad[visibility_filter] * opt.batch_size / visibility_count[visibility_filter]
                batch_viewspace_point_grad = batch_viewspace_point_grad.unsqueeze(1)

                dy_visibility_count = torch.stack(batch_dy_visibility_filter, 1).sum(1)
                dy_visibility_filter = dy_visibility_count > 0

                dy_radii = torch.stack(batch_dy_radii, 1).max(1)[0]

                batch_viewspace_dy_point_grad = torch.stack(batch_dy_point_grad, 1).sum(1)
                batch_viewspace_dy_point_grad[dy_visibility_filter] = batch_viewspace_dy_point_grad[dy_visibility_filter] * opt.batch_size / dy_visibility_count[dy_visibility_filter]
                batch_viewspace_dy_point_grad = batch_viewspace_dy_point_grad.unsqueeze(1)

            with torch.no_grad():
                # logger
                test_psnr, avg_psnr = logger_eval(args.logger, logger, iteration, losses, None, save_milestones,
                                                  training_dataset, nerfmodel.test_cam_dataset, sugar, sugar.render_image_3d_gaussian_rasterizer,
                                                  render_canonical=render_canonical, pred_st_color=pred_st_color)

                # Print loss
                train_losses.append(loss.detach().item())
                # if iteration % 2 == 0:
                progress.update(progress_task, advance=1, description=f"Iteration={iteration}, loss: {loss.item():>4f}, l1: {L1.item():>5f}, Lssim: {Lssim.item():>4f}, dynum: {sugar.n_dy_points}")

                # Save model
                if iteration in save_milestones:
                    if test_psnr >= best_psnr:
                        best_psnr = test_psnr
                        CONSOLE.print("[ITER {}] Saving best checkpoint".format(iteration))
                        model_path = os.path.join(sugar_checkpoint_path, f'best.pt')
                        sugar.save_model(path=model_path, iteration=iteration, aabb=[xyz_max, xyz_min])
                    else:
                        if avg_psnr >= best_avg_psnr:
                            best_avg_psnr = avg_psnr
                            CONSOLE.print("[ITER {}] Saving best avg checkpoint".format(iteration))
                            model_path = os.path.join(sugar_checkpoint_path, f'best_avg.pt')
                            sugar.save_model(path=model_path, iteration=iteration, aabb=[xyz_max, xyz_min])
                if iteration in save_iteration:
                    model_path = os.path.join(sugar_checkpoint_path, f'iteration_{iteration}.pt')
                    sugar.save_model(path=model_path, iteration=iteration, aabb=[xyz_max, xyz_min], optimizer_state_dict=optimizer.state_dict())

            # Densification
            with torch.no_grad():
                if iteration < densify_until_iter:
                    if opt.batch_size == 1:
                        gaussian_densifier.update_densification_stats(viewspace_points, radii[:sugar.n_st_points], visibility_filter[:sugar.n_st_points])
                        gaussian_densifier.update_dy_densification_stats(viewspace_points, radii[sugar.n_st_points:],
                                                                         visibility_filter[sugar.n_st_points:])
                    else:
                        gaussian_densifier.max_radii2D[visibility_filter] = torch.max(gaussian_densifier.max_radii2D[visibility_filter],
                                                                                      radii[visibility_filter])
                        gaussian_densifier.update_densification_stats_grad(batch_viewspace_point_grad, visibility_filter)

                        gaussian_densifier.dy_max_radii2D[dy_visibility_filter] = torch.max(gaussian_densifier.dy_max_radii2D[dy_visibility_filter],
                                                                                      dy_radii[dy_visibility_filter])
                        gaussian_densifier.update_dy_densification_stats_grad(batch_viewspace_dy_point_grad, dy_visibility_filter)

                    if iteration > densify_from_iter and iteration % densification_interval == 0:
                        # size_threshold = 20 if iteration > opacity_reset_interval else None
                        dy_num_thre = 150_000
                        gaussian_densifier.densify_and_prune(dy_num_thre, densify_grad_threshold, prune_opacity_threshold,
                                                             cameras_spatial_extent)

                        gaussian_densifier.progressive_decrease_opacity()
                        gaussian_densifier.progressive_decrease_dy_opacity()

                        if regularize and (iteration > regularize_from) and (iteration >= start_reset_neighbors_from):
                            sugar.reset_neighbors()  # update neighbor

                # Prune low-opacity gaussians for optimizing triangles
                if iteration > (start_sdf_regularization_from+1) and iteration % prune_low_opacity_gaussians_interval == 0:
                    prune_mask = gaussian_densifier.prune_st_opacity(prune_hard_opacity_threshold)
                    gaussian_densifier.prune_st_points(prune_mask)
                    # prune_mask = gaussian_densifier.prune_dy_opacity(prune_hard_opacity_threshold)
                    # gaussian_densifier.prune_dy_points(prune_mask)
                    CONSOLE.print(f'[INFO] Pruning finished: {sugar.n_st_points} st gaussians left ')

                    if regularize and iteration >= start_reset_neighbors_from:
                        sugar.reset_neighbors()

                    torch.cuda.empty_cache()

            # Optimization step
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            # with torch.no_grad():
            #     sugar._trbf_scale.data = torch.clamp(sugar._trbf_scale.data, min=0.00001)

            if iteration >= num_iterations:
                progress.stop()
                sys.exit(0)


def sd_decouple_sugar_trainer_wo_reg(args):
    # ====================Parameters====================
    opt = args.opt

    # Regularization
    alpha_reg = False
    scale_reg = False
    dynamic_mask_regularization = True
    hexplane = True if opt.deformation_method == 'hex' else False
    enforce_entropy_regularization = False
    if enforce_entropy_regularization:
        start_entropy_regularization_from = 14000  # 7000
        end_entropy_regularization_at = 30_000  # 9000
        entropy_regularization_factor = 0.1

    regularize_sdf = False
    if regularize_sdf:
        beta_mode = 'average'  # 'learnable', 'average' or 'weighted_average'

        start_sdf_regularization_from = start_entropy_regularization_from + 2000  # 9000

        use_sdf_estimation_loss = True
        enforce_samples_to_be_on_surface = False
        if use_sdf_estimation_loss or enforce_samples_to_be_on_surface:
            sdf_estimation_mode = 'sdf'  # 'sdf' or 'density'
            # sdf_estimation_factor = 0.2  # 0.1 or 0.2?
            samples_on_surface_factor = 0.2  # 0.05

            squared_sdf_estimation_loss = False
            squared_samples_on_surface_loss = False

            normalize_by_sdf_std = False

            start_sdf_estimation_from = start_sdf_regularization_from

            sample_only_in_gaussians_close_to_surface = True
            close_gaussian_threshold = 2.  # 2.

            backpropagate_gradients_through_depth = True  # True

        density_factor = 1. / 16.  # Should be equal to 1. / regularity_knn
        if (use_sdf_estimation_loss or enforce_samples_to_be_on_surface) and sdf_estimation_mode == 'density':
            density_factor = 1.

        use_sdf_better_normal_loss = True
        if use_sdf_better_normal_loss:
            start_sdf_better_normal_from = start_sdf_regularization_from
            # sdf_better_normal_factor = 0.2  # 0.1 or 0.2?
            sdf_better_normal_gradient_through_normal_only = True

        density_threshold = 1.  # 0.5 * density_factor
        n_samples_for_sdf_regularization = 300_000  # 300_000  1_000_000
        sdf_sampling_scale_factor = 1.5
        sdf_sampling_proportional_to_volume = False
    else:
        beta_mode = None

    if regularize_sdf:
        regularize = True
        regularity_knn = 16  # 16
        regularity_samples = -1  # Retry with 1000, 10000
        reset_neighbors_every = 500  # 500 until now
        regularize_from = start_sdf_regularization_from  # 0 until now
        start_reset_neighbors_from = regularize_from + 1  # 0 until now (should be equal to regularize_from + 1?)
    else:
        regularize = False
        regularity_knn = 0

    # not bind_to_surface_mesh in this stage
    o3d_mesh = None

    # Opacity management
    prune_low_opacity_gaussians_interval = 2000
    prune_hard_opacity_threshold = 0.5

    # parameters from config file
    sdf_estimation_factor = args.estimation_factor
    sdf_better_normal_factor = args.normal_factor
    dymodelparams = args.DyModelParams
    dyoptimizationparams = args.DyOptimizationParams
    dypipelineparams = args.DyPipelineParams

    # densify_until_iter = dyoptimizationparams.densify_until_iter
    num_iterations = 14000  # same to 4dgs
    if enforce_entropy_regularization:
        end_entropy_regularization_at = num_iterations
    # -----Log and save-----
    save_milestones = [i for i in range(0, num_iterations+1, 500)]
    save_iteration = [16500, 18000]

    # Densifier and pruning
    densify_from_iter = dyoptimizationparams.densify_from_iter  # 100
    densify_until_iter = dyoptimizationparams.densify_until_iter
    # densify_until_iter = 10000  # same to 4dgs

    densification_interval = dyoptimizationparams.densification_interval  # 100
    opacity_reset_interval = dyoptimizationparams.opacity_reset_interval  # 3000
    densify_grad_threshold = dyoptimizationparams.densify_grad_threshold  # 0.0002
    prune_opacity_threshold = dyoptimizationparams.thresh_opa_prune  # 0.005
    # ====================End of parameters====================

    opt.output_dir = os.path.join(opt.output_dir, "sd_gs", opt.model_path.split("/")[-1])

    # Creates save directory if it does not exist
    os.makedirs(opt.output_dir, exist_ok=True)
    sugar_checkpoint_path = create_dir(opt.output_dir, f'woreg_all')
    os.makedirs(sugar_checkpoint_path, exist_ok=True)

    CONSOLE.print("-----Parsed parameters-----")
    CONSOLE.print("Source path:", )
    CONSOLE.print("Gaussian Splatting checkpoint path:", opt.model_path)
    CONSOLE.print("SUGAR checkpoint path:", sugar_checkpoint_path)
    CONSOLE.print("---------------------------")

    # ====================Load NeRF model and training data====================
    # -----Model parameters-----
    initialize_from_trained_3dgs = not dymodelparams.init_from_pcd
    sh_warmup = dymodelparams.init_from_pcd

    # Load dataset and 4dsh gaussian model
    CONSOLE.print(f"\nLoading config {opt.model_path}...")
    nerfmodel = FourDSHGaussianSplattingWrapper(
        source_path=opt.source_path,
        output_path=opt.model_path,
        pipeline=opt.rdpip,
        model_params=dymodelparams,
        pipeline_params=dypipelineparams,
        opt_params=dyoptimizationparams,
        time_ordered=False,
        duration=opt.time_duration,
        rot_4d=opt.rot_4d,
        force_sh_3d=opt.force_sh_3d,
        num_pts=opt.num_pts,
        num_pts_ratio=opt.num_pts_ratio,
        )

    CONSOLE.print(f'{len(nerfmodel.train_cam_dataset)} training images detected.')

    CONSOLE.print(f'\n Camera resolution scaled to '
          f'{nerfmodel.image_height} x {nerfmodel.image_width}'
    )

    if args.exp_name is not None:
        checkpoint_path = os.path.join(opt.output_dir, args.exp_name, f'iteration_{args.iteration_to_load}.pt')
        assert os.path.exists(checkpoint_path), f"the checkpoint not found in {checkpoint_path}"
        CONSOLE.print(f"loaded checkpoint from {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location='cuda')
        state_dict = checkpoint['state_dict']
        pre_iteration = checkpoint['iteration']
        optimizer_state = checkpoint['optimizer_state_dict']
        points = state_dict['_points'].float().cuda()
        dy_points = state_dict['_dy_points'].float().cuda()
        features_dc = SH2RGB(state_dict['_features_dc'].squeeze(dim=1)).float()
        dy_colors = SH2RGB(state_dict['_dy_features_dc'].squeeze(dim=1)).float()
    else:
        CONSOLE.print("Initializing model from colmap point cloud")
        points = torch.tensor(np.asarray(nerfmodel.pcd.points)).float().cuda()
        features_dc = torch.tensor(np.asarray(nerfmodel.pcd.colors)).float()
        dy_points = None
        dy_colors = None
        if nerfmodel.random_pcd is not None:
            dy_points = torch.tensor(np.asarray(nerfmodel.random_pcd.points)).float().cuda()
            dy_colors = torch.tensor(np.asarray(nerfmodel.random_pcd.colors)).float()

    # ====================Initialize SuGaR model====================
    # Construct SuGaR model
    sugar = SD_hexgs(
        nerfmodel=nerfmodel,
        rgbfunction=opt.rgbfunction,
        pipeline=opt.rdpip,
        points=points,
        colors=features_dc,
        time_duration=opt.time_duration,
        deformation_method=opt.deformation_method,
        dy_colors=dy_colors,
        dy_points=dy_points,
        initialize=True,
        sh_levels=3,
        learnable_positions=True,
        triangle_scale=1,
        keep_track_of_knn=regularize,
        knn_to_track=regularity_knn,
        freeze_gaussians=False,
        surface_mesh_to_bind=o3d_mesh,
        surface_mesh_thickness=None,
        learn_surface_mesh_positions=True,
        learn_surface_mesh_opacity=True,
        learn_surface_mesh_scales=True,
        n_gaussians_per_surface_triangle=1,
    )

    if hexplane:
        xyz_max = nerfmodel.pcd.points.max(axis=0)
        xyz_min = nerfmodel.pcd.points.min(axis=0)
        sugar.dy_gs_predictor.deformation.deformation_net.set_aabb(xyz_max, xyz_min)
        # sugar.rgbdecoder.deformation.deformation_net.set_aabb(xyz_max, xyz_min)

    if args.exp_name is not None:
        sugar.load_state_dict(state_dict, strict=True)
        sugar.active_sh_level = 3

    CONSOLE.print(f'\nSuGaR model has been initialized.')
    CONSOLE.print(f'Checkpoints will be saved in {sugar_checkpoint_path}')

    torch.cuda.empty_cache()

    # ====================Initialize optimizer====================
    opt_params = OptimizationParams(dyoptimizationparams)

    cameras_spatial_extent = sugar.get_cameras_spatial_extent()
    optimizer = PNDGaussianOptimizer(sugar, opt_params, spatial_lr_scale=cameras_spatial_extent)
    if args.exp_name is not None:
        optimizer.load_state_dict(optimizer_state)
    CONSOLE.print("Optimizer initialized.")

    # ====================Initialize densifier====================
    gaussian_densifier = SD_PolyDensifier(
        sugar_model=sugar,
        sugar_optimizer=optimizer,
        grad_threshold=densify_grad_threshold,
        min_opacity=prune_opacity_threshold,
        max_screen_size=20,
        scene_extent=cameras_spatial_extent,
        percent_dense=dyoptimizationparams.percent_dense,
        )
    CONSOLE.print("Densifier initialized.")

    # ====================Create dataloader====================
    training_dataset = nerfmodel.train_cam_dataset
    training_dataloader = DataLoader(training_dataset, batch_size=opt.batch_size, shuffle=True, num_workers=3,
                                     collate_fn=lambda x: x, pin_memory=False, drop_last=True)

    # ====================Start training====================
    # logger setup
    # args.logger = 'none'
    if args.logger == 'wandb':
        import wandb
        wandb.init(project="3dgs_sd_sugar", name='all')
        logger = wandb
    elif args.logger == 'tb':
        from torch.utils.tensorboard import SummaryWriter
        logger = SummaryWriter(sugar_checkpoint_path)
    else:
        CONSOLE.print("Logger not available: not logging progress")
        logger = None

    sugar.train()

    train_losses = []

    progress = Progress(
        console=CONSOLE
    )
    progress_task = progress.add_task(description="Training", total=num_iterations)
    progress.start()

    best_psnr = 0.0
    best_avg_psnr = 0.0

    iteration = 0
    render_canonical = True
    pred_st_color = False
    start_dynamic = 1501
    if args.exp_name is not None:
        iteration = pre_iteration
        render_canonical = False
        dynamic_mask_regularization = False

    for epoch in range(9_999_999):
        # batch training
        for data in training_dataloader:
            iteration += 1

            if iteration >= start_dynamic:
                render_canonical = False

            if iteration == 6000:
                dynamic_mask_regularization = False

            # Update learning rates
            optimizer.update_learning_rate(iteration)

            # Every 1000 its we increase the levels of SH up to a maximum degree
            if not initialize_from_trained_3dgs and (iteration % dyoptimizationparams.sh_increase_interval == 0):
                sugar.oneupSHdegree()

            batch_point_grad, batch_visibility_filter, batch_radii = [], [], []
            batch_dy_point_grad, batch_dy_visibility_filter, batch_dy_radii = [], [], []

            # We iterate per image in batch
            for i in range(opt.batch_size):
                gt_image, gs_camera, p3d_camera = data[i]
                gt_image = gt_image.cuda()
                gs_camera = gs_camera.cuda()
                p3d_camera = p3d_camera.cuda()

                outputs = sugar.render_image_3d_gaussian_rasterizer(
                    nerf_camera=gs_camera,
                    p3d_camera=p3d_camera,
                    time_idx=None,
                    iteration=iteration,
                    verbose=False,
                    bg_color_channel=None,
                    pred_st_color=pred_st_color,
                    render_canonical=render_canonical,
                    render_static_only=False,
                    render_dynamic_only=False,
                    return_2d_radii=True,
                    return_opacities=enforce_entropy_regularization,
                    return_dynamic_gs=not render_canonical,
                )

                pred_rgb = outputs['image']
                radii = outputs['radii']
                visibility_filter = outputs['visibility_filter']
                viewspace_points = outputs['viewspace_points']

                # Compute loss
                L1 = l1_loss(pred_rgb, gt_image)
                Lssim = 1.0 - ssim(pred_rgb, gt_image)
                loss = (1.0 - dyoptimizationparams.lambda_dssim) * L1 + dyoptimizationparams.lambda_dssim * Lssim

                # dynamic loss
                mask = gs_camera.dynamic_mask
                mask = mask.unsqueeze(0).repeat(3, 1, 1)
                dyL1 = l1_loss_mask(pred_rgb * mask, gt_image * mask, mask)
                loss = loss + dyL1

                # loss dict used for logger
                losses = {'L1': L1.item(), 'Lssim': Lssim.item(), 'Lrgb': loss.item(), 'dyL1': dyL1.item()}

                # regularize hexplane
                if hexplane and not render_canonical:
                    tv_loss = sugar.dy_gs_predictor.deformation.compute_regulation(plane_tv_weight=0.0002, time_smoothness_weight=0.001, l1_time_planes_weight=0.0001)
                    losses['Ltv'] = tv_loss
                    loss = loss + tv_loss

                # regularize transmittance work with progressive_decrease_opacity()
                if alpha_reg and (densify_from_iter < iteration < densify_until_iter):
                    residual_transmittance = 1.0 - outputs['alpha']
                    Ltransmittance = 0.1 * residual_transmittance.mean()
                    losses['Ltransmittance'] = Ltransmittance
                    loss = loss + Ltransmittance

                if enforce_entropy_regularization and start_entropy_regularization_from < iteration < end_entropy_regularization_at:
                    if iteration == start_entropy_regularization_from + 1:
                        CONSOLE.print("[INFO] Starting entropy regularization.")
                    st_visibility_filter = visibility_filter[:sugar.n_st_points]
                    vis_opacities = sugar.strengths[st_visibility_filter]
                    Lentropy = entropy_regularization_factor * (
                            - vis_opacities * torch.log(vis_opacities + 1e-10)
                            - (1 - vis_opacities) * torch.log(1 - vis_opacities + 1e-10)).mean()
                    losses['Lentropy'] = Lentropy
                    loss = loss + Lentropy

                # scale loss
                if scale_reg and iteration > 1500:
                    # size_mask = sugar.dy_scaling.max(dim=1).values > 0.1 * cameras_spatial_extent
                    # if size_mask.sum() > 0:
                    #     dy_scale = 0.1 * (sugar.dy_scaling[size_mask].max(dim=1).values - 0.1 * cameras_spatial_extent).mean()
                    #     losses['Lscale'] = dy_scale
                    #     loss = loss + dy_scale
                    size_mask = outputs['dy_scales'].max(dim=1).values > 0.1 * cameras_spatial_extent
                    if size_mask.sum() > 0:
                        dy_scale = 0.1 * (outputs['dy_scales'][size_mask].max(dim=1).values - 0.1 * cameras_spatial_extent).mean()
                        losses['Lscale'] = dy_scale
                        loss = loss + dy_scale

                    st_size_mask = sugar.scaling.max(dim=1).values > 0.1 * cameras_spatial_extent
                    if st_size_mask.sum() > 0:
                        st_scale = 0.1 * (sugar.scaling[st_size_mask].max(dim=1).values - 0.1 * cameras_spatial_extent).mean()
                        if 'Lscale' not in losses.keys():
                            losses['Lscale'] = st_scale
                        else:
                            losses['Lscale'] += st_scale
                        loss = loss + st_scale

                # let dynamic area to 0 in static gaussian
                if dynamic_mask_regularization and (iteration < 500):
                    st_render = sugar.render_image_3d_gaussian_rasterizer(
                        nerf_camera=gs_camera,
                        p3d_camera=p3d_camera,
                        time_idx=None,
                        iteration=iteration,
                        render_static_only=True,
                        bg_color_channel=None,
                        render_canonical=render_canonical,
                        return_opacities=True,
                    )
                    st_rgb = st_render['image']
                    st_dy_rgb = st_rgb * mask
                    Lst = torch.sum(st_dy_rgb) / torch.sum(mask)
                    losses['Ldy_st'] = Lst
                    loss = loss + Lst

                # let static area to 0 in dynamic gaussian
                #  or (iteration % 1000 > 900)
                if dynamic_mask_regularization and ((500 < iteration < 1000)):
                    dy_render = sugar.render_image_3d_gaussian_rasterizer(
                        nerf_camera=gs_camera,
                        p3d_camera=p3d_camera,
                        time_idx=None,
                        iteration=iteration,
                        render_dynamic_only=True,
                        bg_color_channel=None,
                        render_canonical=render_canonical,
                        return_opacities=True,
                    )
                    dy_rgb = dy_render['image']
                    dy_st_rgb = dy_rgb * ~mask
                    Ldy = torch.sum(dy_st_rgb) / torch.sum(~mask)
                    losses['Ldy_st'] = Ldy
                    loss = loss + Ldy

                if iteration > 1000 and 100 < (iteration % 1000) < 200:
                    st_render = sugar.render_image_3d_gaussian_rasterizer(
                        nerf_camera=gs_camera,
                        p3d_camera=p3d_camera,
                        time_idx=None,
                        iteration=iteration,
                        render_static_only=True,
                        bg_color_channel=None,
                        render_canonical=render_canonical,
                        return_opacities=True,
                    )
                    st_rgb = st_render['image']
                    st_st_rgb = st_rgb * ~mask
                    Lstst = l1_loss_mask(st_st_rgb * ~mask, gt_image * ~mask, ~mask)
                    losses['Lstst'] = Lstst
                    loss = loss + Lstst

                # sdf regularization
                if regularize:
                    if iteration > regularize_from:
                        if (iteration >= start_reset_neighbors_from) and (
                                (iteration == regularize_from + 1) or (iteration % reset_neighbors_every == 0)):
                            sugar.reset_neighbors()

                        if iteration > start_sdf_regularization_from:
                            if iteration == start_sdf_regularization_from + 1:
                                best_psnr = 0.0
                                best_avg_psnr = 0.0
                                CONSOLE.print("[INFO] Starting SDF regularization.")

                            sampling_mask = visibility_filter[:sugar.n_st_points]

                            if (use_sdf_estimation_loss or enforce_samples_to_be_on_surface) and iteration > start_sdf_estimation_from:

                                fov_camera = p3d_camera

                                # Render a depth map using gaussian splatting
                                if backpropagate_gradients_through_depth:
                                    depth = outputs['depth'].transpose(0, 1).transpose(1, 2)
                                    depth = depth[..., 0]
                                else:
                                    with torch.no_grad():
                                        depth = outputs['depth'].transpose(0, 1).transpose(1, 2)
                                        depth = depth[..., 0]

                            # If needed, compute which gaussians are close to the surface in the depth map.
                            # Then, we sample points only in these gaussians.
                            # TODO: Compute projections only for gaussians in visibility filter.
                            # TODO: Is the torch.no_grad() a good idea?
                            if sample_only_in_gaussians_close_to_surface:
                                with torch.no_grad():
                                    gaussian_to_camera = torch.nn.functional.normalize(fov_camera.get_camera_center() - sugar.points, dim=-1)
                                    gaussian_centers_in_camera_space = fov_camera.get_world_to_view_transform().transform_points(sugar.points)

                                    gaussian_centers_z = gaussian_centers_in_camera_space[..., 2] + 0.
                                    gaussian_centers_map_z = sugar.get_points_depth_in_depth_map(fov_camera, depth,
                                                                                                 gaussian_centers_in_camera_space)

                                    gaussian_standard_deviations = (
                                            sugar.scaling * quaternion_apply(quaternion_invert(sugar.quaternions), gaussian_to_camera)
                                    ).norm(dim=-1)

                                    gaussians_close_to_surface = (gaussian_centers_map_z - gaussian_centers_z).abs() < close_gaussian_threshold * gaussian_standard_deviations
                                    sampling_mask = sampling_mask * gaussians_close_to_surface

                            n_gaussians_in_sampling = sampling_mask.sum()
                            if n_gaussians_in_sampling > 0:
                                n_samples = n_samples_for_sdf_regularization
                                if n_samples > sugar.n_st_points:
                                    n_samples = sugar.n_st_points

                                sdf_samples, sdf_gaussian_idx = sugar.sample_points_in_gaussians(
                                    num_samples=n_samples,
                                    sampling_scale_factor=sdf_sampling_scale_factor,  # 1.5
                                    mask=sampling_mask,
                                    probabilities_proportional_to_volume=sdf_sampling_proportional_to_volume,  # False
                                )

                                if use_sdf_estimation_loss or use_sdf_better_normal_loss:  # True
                                    fields = sugar.get_field_values(
                                        sdf_samples, sdf_gaussian_idx,
                                        return_sdf=(use_sdf_estimation_loss or enforce_samples_to_be_on_surface) and (
                                                sdf_estimation_mode == 'sdf') and iteration > start_sdf_estimation_from,
                                        density_threshold=density_threshold,
                                        density_factor=density_factor,
                                        return_sdf_grad=False,
                                        sdf_grad_max_value=10.,
                                        return_closest_gaussian_opacities=use_sdf_better_normal_loss and iteration > start_sdf_better_normal_from,
                                        return_beta=(use_sdf_estimation_loss or enforce_samples_to_be_on_surface) and (
                                                sdf_estimation_mode == 'density') and iteration > start_sdf_estimation_from,
                                    )

                                if (use_sdf_estimation_loss or enforce_samples_to_be_on_surface) and iteration > start_sdf_estimation_from:
                                    # Compute the depth of the points in the gaussians
                                    sdf_samples_in_camera_space = fov_camera.get_world_to_view_transform().transform_points(sdf_samples)
                                    sdf_samples_z = sdf_samples_in_camera_space[..., 2] + 0.
                                    proj_mask = sdf_samples_z > fov_camera.znear
                                    sdf_samples_map_z = sugar.get_points_depth_in_depth_map(fov_camera, depth,
                                                                                            sdf_samples_in_camera_space[proj_mask])
                                    sdf_estimation = sdf_samples_map_z - sdf_samples_z[proj_mask]

                                    if not sample_only_in_gaussians_close_to_surface:  # not False
                                        raise NotImplementedError("Not implemented yet.")

                                    with torch.no_grad():
                                        if normalize_by_sdf_std:
                                            sdf_sample_std = gaussian_standard_deviations[sdf_gaussian_idx][proj_mask]
                                        else:
                                            sdf_sample_std = sugar.get_cameras_spatial_extent() / 10.

                                    if use_sdf_estimation_loss:  # True
                                        if sdf_estimation_mode == 'sdf':
                                            sdf_values = fields['sdf'][proj_mask]
                                            if squared_sdf_estimation_loss:
                                                sdf_estimation_loss = ((sdf_values - sdf_estimation.abs()) / sdf_sample_std).pow(2)
                                            else:
                                                sdf_estimation_loss = (sdf_values - sdf_estimation.abs()).abs() / sdf_sample_std
                                            Lsdf = sdf_estimation_factor * sdf_estimation_loss.clamp(
                                                max=10. * sugar.get_cameras_spatial_extent()).mean()
                                            losses['Lsdf'] = Lsdf
                                            loss = loss + Lsdf
                                        elif sdf_estimation_mode == 'density':
                                            beta = fields['beta'][proj_mask]
                                            densities = fields['density'][proj_mask]
                                            target_densities = torch.exp(-0.5 * sdf_estimation.pow(2) / beta.pow(2))
                                            if squared_sdf_estimation_loss:
                                                sdf_estimation_loss = ((densities - target_densities)).pow(2)
                                            else:
                                                sdf_estimation_loss = (densities - target_densities).abs()
                                            Ldensity = sdf_estimation_factor * sdf_estimation_loss.mean()
                                            losses['Ldensity'] = Ldensity
                                            loss = loss + Ldensity
                                        else:
                                            raise ValueError(f"Unknown sdf_estimation_mode: {sdf_estimation_mode}")

                                    if enforce_samples_to_be_on_surface:  # False
                                        if squared_samples_on_surface_loss:
                                            samples_on_surface_loss = (sdf_estimation / sdf_sample_std).pow(2)
                                        else:
                                            samples_on_surface_loss = sdf_estimation.abs() / sdf_sample_std
                                        Less = samples_on_surface_factor * samples_on_surface_loss.clamp(
                                            max=10. * sugar.get_cameras_spatial_extent()).mean()
                                        losses['Less'] = Less
                                        loss = loss + Less

                                if use_sdf_better_normal_loss and (iteration > start_sdf_better_normal_from):

                                    closest_gaussians_idx = sugar.knn_idx[sdf_gaussian_idx]
                                    # Compute minimum scaling
                                    closest_min_scaling = sugar.scaling.min(dim=-1)[0][closest_gaussians_idx].detach().view(
                                        len(sdf_samples), -1)

                                    # Compute normals and flip their sign if needed
                                    closest_gaussian_normals = sugar.get_normals(estimate_from_points=False)[closest_gaussians_idx]
                                    samples_gaussian_normals = sugar.get_normals(estimate_from_points=False)[sdf_gaussian_idx]
                                    closest_gaussian_normals = closest_gaussian_normals * torch.sign(
                                        (closest_gaussian_normals * samples_gaussian_normals[:, None]).sum(dim=-1, keepdim=True)
                                    ).detach()

                                    # Compute weights for normal regularization, based on the gradient of the sdf
                                    closest_gaussian_opacities = fields[
                                        'closest_gaussian_opacities'].detach()  # Shape is (n_samples, n_neighbors)
                                    normal_weights = ((sdf_samples[:, None] - sugar.points[
                                        closest_gaussians_idx]) * closest_gaussian_normals).sum(
                                        dim=-1).abs()  # Shape is (n_samples, n_neighbors)
                                    if sdf_better_normal_gradient_through_normal_only:
                                        normal_weights = normal_weights.detach()
                                    normal_weights = closest_gaussian_opacities * normal_weights / closest_min_scaling.clamp(
                                        min=1e-6) ** 2  # Shape is (n_samples, n_neighbors)

                                    # The weights should have a sum of 1 because of the eikonal constraint
                                    normal_weights_sum = normal_weights.sum(dim=-1).detach()  # Shape is (n_samples,)
                                    normal_weights = normal_weights / normal_weights_sum.unsqueeze(-1).clamp(
                                        min=1e-6)  # Shape is (n_samples, n_neighbors)

                                    # Compute regularization loss
                                    sdf_better_normal_loss = (
                                            samples_gaussian_normals - (normal_weights[..., None] * closest_gaussian_normals).sum(
                                        dim=-2)
                                    ).pow(2).sum(dim=-1)  # Shape is (n_samples,)
                                    Lsbn = sdf_better_normal_factor * sdf_better_normal_loss.mean()
                                    losses['Lsbn'] = Lsbn
                                    loss = loss + Lsbn
                            else:
                                CONSOLE.log("WARNING: No gaussians available for sampling.")

                # Update parameters
                loss = loss / opt.batch_size
                loss.backward()
                losses['loss'] = loss.item()

                # batch dict used for densification
                if opt.batch_size > 1:
                    points_grad = viewspace_points.grad[:sugar.n_st_points]
                    batch_point_grad.append(torch.norm(points_grad[:, :2], dim=-1))
                    batch_radii.append(radii[:sugar.n_st_points:])
                    batch_visibility_filter.append(visibility_filter[:sugar.n_st_points])

                    dy_points_grad = viewspace_points.grad[sugar.n_st_points:]
                    batch_dy_point_grad.append(torch.norm(dy_points_grad[:, :2], dim=-1))
                    batch_dy_radii.append(radii[sugar.n_st_points:])
                    batch_dy_visibility_filter.append(visibility_filter[sugar.n_st_points:])

            if opt.batch_size > 1:
                # compute batch grad
                visibility_count = torch.stack(batch_visibility_filter, 1).sum(1)
                visibility_filter = visibility_count > 0

                radii = torch.stack(batch_radii, 1).max(1)[0]

                batch_viewspace_point_grad = torch.stack(batch_point_grad, 1).sum(1)
                batch_viewspace_point_grad[visibility_filter] = batch_viewspace_point_grad[visibility_filter] * opt.batch_size / visibility_count[visibility_filter]
                batch_viewspace_point_grad = batch_viewspace_point_grad.unsqueeze(1)

                dy_visibility_count = torch.stack(batch_dy_visibility_filter, 1).sum(1)
                dy_visibility_filter = dy_visibility_count > 0

                dy_radii = torch.stack(batch_dy_radii, 1).max(1)[0]

                batch_viewspace_dy_point_grad = torch.stack(batch_dy_point_grad, 1).sum(1)
                batch_viewspace_dy_point_grad[dy_visibility_filter] = batch_viewspace_dy_point_grad[dy_visibility_filter] * opt.batch_size / dy_visibility_count[dy_visibility_filter]
                batch_viewspace_dy_point_grad = batch_viewspace_dy_point_grad.unsqueeze(1)

            with torch.no_grad():
                # logger
                test_psnr, avg_psnr = logger_eval(args.logger, logger, iteration, losses, None, save_milestones,
                                                  training_dataset, nerfmodel.test_cam_dataset, sugar, sugar.render_image_3d_gaussian_rasterizer,
                                                  render_canonical=render_canonical, pred_st_color=pred_st_color)

                # Print loss
                train_losses.append(loss.detach().item())
                # if iteration % 2 == 0:
                progress.update(progress_task, advance=1, description=f"Iteration={iteration}, loss: {loss.item():>6f}, l1: {L1.item():>6f}, Lssim: {Lssim.item():>6f}")

                # Save model
                if iteration in save_milestones:
                    if test_psnr >= best_psnr:
                        best_psnr = test_psnr
                        CONSOLE.print("[ITER {}] Saving best checkpoint".format(iteration))
                        model_path = os.path.join(sugar_checkpoint_path, f'best.pt')
                        sugar.save_model(path=model_path, iteration=iteration, aabb=[xyz_max, xyz_min])
                    else:
                        if avg_psnr >= best_avg_psnr:
                            best_avg_psnr = avg_psnr
                            CONSOLE.print("[ITER {}] Saving best avg checkpoint".format(iteration))
                            model_path = os.path.join(sugar_checkpoint_path, f'best_avg.pt')
                            sugar.save_model(path=model_path, iteration=iteration, aabb=[xyz_max, xyz_min])
                if iteration in save_iteration:
                    model_path = os.path.join(sugar_checkpoint_path, f'iteration_{iteration}.pt')
                    sugar.save_model(path=model_path, iteration=iteration, aabb=[xyz_max, xyz_min], optimizer_state_dict=optimizer.state_dict())

            # Densification
            with torch.no_grad():
                if iteration < densify_until_iter:
                    if opt.batch_size == 1:
                        gaussian_densifier.update_densification_stats(viewspace_points, radii[:sugar.n_st_points], visibility_filter[:sugar.n_st_points])
                        gaussian_densifier.update_dy_densification_stats(viewspace_points, radii[sugar.n_st_points:],
                                                                         visibility_filter[sugar.n_st_points:])
                    else:
                        gaussian_densifier.max_radii2D[visibility_filter] = torch.max(gaussian_densifier.max_radii2D[visibility_filter],
                                                                                      radii[visibility_filter])
                        gaussian_densifier.update_densification_stats_grad(batch_viewspace_point_grad, visibility_filter)

                        gaussian_densifier.dy_max_radii2D[dy_visibility_filter] = torch.max(gaussian_densifier.dy_max_radii2D[dy_visibility_filter],
                                                                                      dy_radii[dy_visibility_filter])
                        gaussian_densifier.update_dy_densification_stats_grad(batch_viewspace_dy_point_grad, dy_visibility_filter)

                    if iteration > densify_from_iter and iteration % densification_interval == 0:
                        # size_threshold = 20 if iteration > opacity_reset_interval else None
                        # dy_num_thre = 100_000 if iteration < 5000 else 200_000
                        dy_num_thre = 150_000
                        gaussian_densifier.densify_and_prune(dy_num_thre, densify_grad_threshold, prune_opacity_threshold,
                                                             cameras_spatial_extent)

                        # gaussian_densifier.progressive_decrease_opacity()
                        # gaussian_densifier.progressive_decrease_dy_opacity()

                        if regularize and (iteration > regularize_from) and (iteration >= start_reset_neighbors_from):
                            sugar.reset_neighbors()  # update neighbor

                # Prune low-opacity gaussians for optimizing triangles
                if enforce_entropy_regularization and (iteration > (start_sdf_regularization_from+1)) and (iteration % prune_low_opacity_gaussians_interval == 0):
                    prune_mask = gaussian_densifier.prune_st_opacity(prune_hard_opacity_threshold)
                    gaussian_densifier.prune_st_points(prune_mask)
                    # prune_mask = gaussian_densifier.prune_dy_opacity(prune_hard_opacity_threshold)
                    # gaussian_densifier.prune_dy_points(prune_mask)
                    CONSOLE.print(f'[INFO] Pruning finished: {sugar.n_st_points} st gaussians left ')

                    if regularize and iteration >= start_reset_neighbors_from:
                        sugar.reset_neighbors()

                    torch.cuda.empty_cache()

            # Optimization step
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            if iteration >= num_iterations:
                progress.stop()
                CONSOLE.print(f'Training finished! Checkpoints was saved in {sugar_checkpoint_path}')
                sys.exit(0)
