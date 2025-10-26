import os
import math
import numpy as np
import open3d as o3d
import torch
from pytorch3d.renderer import RasterizationSettings, MeshRasterizer
from edgegaussian_scene.gs_model import FourDSHGaussianSplattingWrapper
from edgegaussian_scene.poly_mlp_decouple_model import SuGaR
from edgegaussian_utils.general_utils import str2bool
from edgegaussian_utils.spherical_harmonics import SH2RGB

from rich.console import Console


def extract_mesh_from_sd_sugar(args):
    CONSOLE = Console(width=120)
    
    all_sugar_mesh_paths = []

    # ========== Parameters ==========
    prune_low_opacity_gaussians = True
    low_opacity_gaussian_pruning_threshold = 0.5

    # Surface level extraction parameters
    n_total_points = 10_000_000
    use_gaussian_depth_for_surface_levels = False  # False until now
    surface_level_triangle_scale = 2.  # 2.
    # surface_level_triangle_scale = -2 * np.log(surface_level)
    surface_level_primitive_types = 'diamond'  # 'diamond'
    surface_level_splat_mesh = True  # True
    surface_level_n_points_in_range = 21  # 21
    surface_level_range_size = 3.0  # 3.0
    surface_level_n_points_per_pass = 2_000_000  # '2_000_000'
    surface_level_knn_to_track = 16  # 16
    flat_surface_level_normals = False  # False

    use_fast_method = True  # TODO: Was False before, but True seems better

    # Mesh computation parameters
    fg_bbox_factor = 1.  # 1.
    bg_bbox_factor = 4.  # 4.
    poisson_depth = 10  # 10
    decimate_mesh = True
    clean_mesh = True
    
    # Vanilla 4DGS data
    iteration_to_load = args.iteration_to_load
    dymodelparams = args.DyModelParams
    dyoptimizationparams = args.DyOptimizationParams
    dypipelineparams = args.DyPipelineParams
    
    # Coarse model path
    sugar_checkpoint_path = args.coarse_model_path

    opt = args.opt
    # Surface levels to extract
    if opt.surface_level is None:
        surface_levels = [0.1, 0.3, 0.5]
    else:
        surface_levels = [opt.surface_level]
    surface_levels = [0.3]
        
    # Decimation targets
    if args.decimation_target is None:
        decimation_targets = [300_000, 1_000_000]
    else:
        decimation_targets = [args.decimation_target]
    decimation_targets = [300_000]
    # decimation_targets = [1_000_000]

    if args.mesh_output_dir is None:
        opt.mesh_output_dir = sugar_checkpoint_path
    else:
        opt.mesh_output_dir = args.mesh_output_dir

    os.makedirs(opt.mesh_output_dir, exist_ok=True)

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
        
        fg_bbox_min = opt.bboxmin
        fg_bbox_max = opt.bboxmax
        
    use_centers_to_extract_mesh = args.use_centers_to_extract_mesh
    use_marching_cubes = args.use_marching_cubes

    CONSOLE.print("-----Parameters-----")
    CONSOLE.print("Source path:", opt.source_path)
    CONSOLE.print("Gaussian Splatting Checkpoint path:", opt.model_path)
    CONSOLE.print("Coarse model Checkpoint path:", sugar_checkpoint_path)
    CONSOLE.print("Mesh output path:", opt.mesh_output_dir)
    CONSOLE.print("Surface levels:", surface_levels)
    CONSOLE.print("Decimation targets:", decimation_targets)
    CONSOLE.print("Use custom bbox:", use_custom_bbox)
    CONSOLE.print("--------------------")
    
    # Load the initial 3DGS model
    CONSOLE.print(f"Loading the initial 3DGS model from path {opt.model_path}...")
    nerfmodel = FourDSHGaussianSplattingWrapper(
        source_path=opt.source_path,
        output_path=opt.model_path,
        pipeline=opt.rdpip,
        model_params=dymodelparams,
        pipeline_params=dypipelineparams,
        opt_params=dyoptimizationparams,
        duration=opt.time_duration,
        time_ordered=True,
        rot_4d=opt.rot_4d,
        force_sh_3d=opt.force_sh_3d,
        num_pts=opt.num_pts,
        num_pts_ratio=opt.num_pts_ratio,
        )

    # Load the coarse model
    model_path = os.path.join(sugar_checkpoint_path, 'best_avg.pt')  # best_avg.pt
    CONSOLE.print(f"\nLoading the SD SuGaR model from path {model_path}")
    checkpoint = torch.load(model_path, map_location='cuda')
    state_dict = checkpoint['state_dict']
    pre_iteration = checkpoint['iteration']
    points = state_dict['_points'].float().cuda()
    dy_points = state_dict['_dy_points'].float().cuda()
    features_dc = SH2RGB(state_dict['_features_dc'].squeeze(dim=1)).float()
    dy_colors = SH2RGB(state_dict['_dy_features_dc'].squeeze(dim=1)).float()

    sugar = SuGaR(
        nerfmodel=nerfmodel,
        rgbfunction=None,
        pipeline=opt.rdpip,
        points=points,
        colors=features_dc,
        time_duration=opt.time_duration,
        deformation_method=opt.deformation_method,
        dy_colors=dy_colors,
        dy_points=dy_points,
        initialize=False,
        sh_levels=3,
        sh_warmup=False,
        keep_track_of_knn=True,
        knn_to_track=16,
        beta_mode='average',  # 'learnable', 'average', 'weighted_average'
        primitive_types='diamond',  # 'diamond', 'square'
        surface_mesh_to_bind=None,  # Open3D mesh
    )
    sugar.load_state_dict(checkpoint['state_dict'], strict=False)
    sugar.eval()

    CONSOLE.print("SD model loaded.")
    
    # Pruning low opacity gaussians
    with torch.no_grad():
        CONSOLE.print("Number of static gaussians:", sugar.n_st_points)
        CONSOLE.print("Opacities min/max/mean:", sugar.strengths.min(), sugar.strengths.max(), sugar.strengths.mean())
        n_quantiles = 10
        for i in range(n_quantiles):
            CONSOLE.print(f'Quantile {i/n_quantiles}:', sugar.strengths.quantile(i/n_quantiles).item())

        if prune_low_opacity_gaussians:
            CONSOLE.print("\nStarting pruning low opacity gaussians...")
            sugar.drop_low_opacity_points(low_opacity_gaussian_pruning_threshold)

            CONSOLE.print("Number of static gaussians left:", sugar.n_st_points)
            CONSOLE.print("Opacities min/max/mean:", sugar.strengths.min(), sugar.strengths.max(), sugar.strengths.mean())
            n_quantiles = 10
            for i in range(n_quantiles):
                CONSOLE.print(f'Quantile {i/n_quantiles}:', sugar.strengths.quantile(i/n_quantiles).item())
            
    # Build the triangle soup that will be used for splatting
    # sugar.primitive_types = 'square'
    sugar.primitive_types = 'diamond'
    sugar.triangle_scale = 2.
    sugar.update_texture_features()
    mesh = sugar.mesh  # init mesh
    
    # Create a mesh renderer
    faces_per_pixel = 10
    max_faces_per_bin = 50_000

    mesh_raster_settings = RasterizationSettings(
        image_size=(sugar.image_height, sugar.image_width),
        blur_radius=0.0, 
        faces_per_pixel=faces_per_pixel,
        max_faces_per_bin=max_faces_per_bin
    )
    
    if not use_marching_cubes:
        if not use_centers_to_extract_mesh:
            # Compute surface levels point clouds
            n_pts_per_frame = int(n_total_points / len(nerfmodel.train_time_gs_cameras.keys())) + 1
            sugar.knn_to_track = surface_level_knn_to_track

            surface_levels_outputs = {}
            for surface_level in surface_levels:
                surface_levels_outputs[surface_level] = {
                    'points': torch.zeros(0, 3, device=sugar.device),
                    'colors': torch.zeros(0, 3, device=sugar.device),
                    'view_directions': torch.zeros(0, 3, device=sugar.device),
                    'pix_to_gaussians': torch.zeros(0, dtype=torch.long, device=sugar.device),
                    'normals': torch.zeros(0, 3, device=sugar.device),
                }

            with torch.no_grad():
                timestamp = nerfmodel.timestamps[0]
                # assert timestamp == 0, "timestamp is error"
                gs_cameras = nerfmodel.train_time_gs_cameras[timestamp]
                p3d_cameras = nerfmodel.train_time_p3d_cameras[timestamp]

                rasterizer = MeshRasterizer(
                    cameras=p3d_cameras[0],
                    raster_settings=mesh_raster_settings,
                )

                for cam_idx in range(len(gs_cameras)):
                    if cam_idx % 2 == 0:
                        CONSOLE.print(f"Processing frame {cam_idx}/{len(gs_cameras)}...")
                        for surface_level in surface_levels:
                            CONSOLE.print(f"Current point cloud for level {surface_level} has {len(surface_levels_outputs[surface_level]['points'])} points.")
                    
                    # Render RGB image with Gaussian splatting
                    gs_camera = gs_cameras[cam_idx]
                    p3d_camera = p3d_cameras[cam_idx]
                    gs_camera = gs_camera.cuda()
                    p3d_camera = p3d_camera.cuda()
                    rgb = sugar.render_image_3d_gaussian_rasterizer(
                        nerf_camera=gs_camera,
                        p3d_camera=p3d_camera,
                        time_idx=None,
                        iteration=None,
                        render_static_only=True,
                        bg_color_channel=None,
                        pred_position=False,
                    ).transpose(0, 1).transpose(1, 2).clamp(min=0., max=1.).contiguous()
                    
                    # Compute surface level points for the current frame
                    if cam_idx == 0:
                        sugar.reset_neighbors(knn_to_track=surface_level_knn_to_track)
                    with torch.no_grad():
                        if use_fast_method:
                            frame_surface_level_outputs = sugar.compute_level_surface_points_from_camera_fast(
                                nerf_camera=gs_camera,
                                p3d_camera=p3d_camera,
                                cam_idx=cam_idx,
                                rasterizer=rasterizer,
                                surface_levels=surface_levels, 
                                n_surface_points=2*n_pts_per_frame,  # TODO: 2*n_pts_per_frame is safe to avoid empty pixels
                                primitive_types=surface_level_primitive_types, 
                                triangle_scale=surface_level_triangle_scale,
                                splat_mesh=surface_level_splat_mesh,  # True
                                n_points_in_range=surface_level_n_points_in_range,
                                range_size=surface_level_range_size,
                                n_points_per_pass=surface_level_n_points_per_pass,
                                density_factor=1.,
                                return_pixel_idx=True,
                                return_gaussian_idx=True,
                                return_normals=True,
                                compute_flat_normals=flat_surface_level_normals,
                                use_gaussian_depth=use_gaussian_depth_for_surface_levels,)
                        
                        for surface_level in surface_levels:
                            img_surface_points = frame_surface_level_outputs[surface_level]['intersection_points']
                            surface_gaussian_idx = frame_surface_level_outputs[surface_level]['gaussian_idx']
                            img_surface_normals = frame_surface_level_outputs[surface_level]['normals']
                            
                            if use_fast_method:
                                pixel_idx = frame_surface_level_outputs[surface_level]['pixel_idx']
                                img_surface_colors = rgb.view(-1, 3)[pixel_idx]
                            else:
                                empty_pixels = frame_surface_level_outputs[surface_level]['empty_pixels']
                                img_surface_colors = rgb.view(-1, 3)[~empty_pixels]
                            
                            img_surface_view_directions = torch.nn.functional.normalize(p3d_camera.get_camera_center() - img_surface_points)
                            img_surface_pix_to_gaussians = surface_gaussian_idx.view(-1)
                            
                            idx = torch.randperm(len(img_surface_points), device=sugar.device)[:n_pts_per_frame]
                            
                            surface_levels_outputs[surface_level]['points'] = torch.cat([surface_levels_outputs[surface_level]['points'], img_surface_points[idx]], dim=0)
                            surface_levels_outputs[surface_level]['colors'] = torch.cat([surface_levels_outputs[surface_level]['colors'], img_surface_colors[idx]], dim=0)
                            surface_levels_outputs[surface_level]['view_directions'] = torch.cat([surface_levels_outputs[surface_level]['view_directions'], img_surface_view_directions[idx]], dim=0)
                            surface_levels_outputs[surface_level]['pix_to_gaussians'] = torch.cat([surface_levels_outputs[surface_level]['pix_to_gaussians'], img_surface_pix_to_gaussians[idx]], dim=0)
                            surface_levels_outputs[surface_level]['normals'] = torch.cat([surface_levels_outputs[surface_level]['normals'], img_surface_normals[idx]], dim=0)

            # -----Processing surface levels-----
            for surface_level in surface_levels:
                CONSOLE.print("\n========== Processing surface level", surface_level, "==========")
                CONSOLE.print(f"Final point cloud for level {surface_level} has {len(surface_levels_outputs[surface_level]['points'])} points.")
                surface_points = surface_levels_outputs[surface_level]['points']
                surface_colors = surface_levels_outputs[surface_level]['colors']
                surface_normals = surface_levels_outputs[surface_level]['normals']

                if use_custom_bbox:
                    CONSOLE.print("Using provided bounding box.")
                    fg_bbox_min_tensor = torch.tensor(fg_bbox_min).to(sugar.device)
                    fg_bbox_max_tensor = torch.tensor(fg_bbox_max).to(sugar.device)
                else:
                    CONSOLE.print("Using default, camera based bounding box.")
                    fg_bbox_min_tensor = - fg_bbox_factor * sugar.get_cameras_spatial_extent() * torch.ones(1, 3, device=sugar.device)
                    fg_bbox_max_tensor = fg_bbox_factor * sugar.get_cameras_spatial_extent() * torch.ones(1, 3, device=sugar.device)
                    
                if opt.center_bbox:
                    _cameras_spatial_extent, _camera_average_xyz = sugar.get_cameras_spatial_extent(return_average_xyz=True)
                    with torch.no_grad():
                        CONSOLE.print("Centering bounding box.")
                        fg_bbox_min_tensor = fg_bbox_min_tensor + _camera_average_xyz
                        fg_bbox_max_tensor = fg_bbox_max_tensor + _camera_average_xyz

                points_idx = torch.arange(len(surface_points))
                fg_mask = (surface_points[points_idx] > fg_bbox_min_tensor).all(dim=-1) * (surface_points[points_idx] < fg_bbox_max_tensor).all(dim=-1)
                if opt.center_bbox:
                    bg_mask = ((surface_points[points_idx] - _camera_average_xyz).abs().max(dim=-1)[0]
                               < bg_bbox_factor * _cameras_spatial_extent) * ~fg_mask
                else:
                    bg_mask = (surface_points[points_idx].abs().max(dim=-1)[0] < bg_bbox_factor * sugar.get_cameras_spatial_extent()) * ~fg_mask

                fg_points = surface_points[points_idx][fg_mask]
                fg_colors = surface_colors[points_idx][fg_mask]
                fg_normals = surface_normals[points_idx][fg_mask]

                bg_points = surface_points[points_idx][bg_mask]
                bg_colors = surface_colors[points_idx][bg_mask]
                bg_normals = surface_normals[points_idx][bg_mask]

                CONSOLE.print("Foreground points:", fg_points.shape, fg_colors.shape, fg_normals.shape)
                CONSOLE.print("Background points:", bg_points.shape, bg_colors.shape, bg_normals.shape)
                
                # ---Compute foreground mesh---
                CONSOLE.print("\n-----Foreground mesh-----")
                if fg_points.shape[0] > 0:
                    CONSOLE.print("Computing points, colors and normals...")
                    fg_pcd = o3d.geometry.PointCloud()
                    fg_pcd.points = o3d.utility.Vector3dVector(fg_points.double().cpu().numpy())
                    fg_pcd.colors = o3d.utility.Vector3dVector(fg_colors.double().cpu().numpy())
                    fg_pcd.normals = o3d.utility.Vector3dVector(fg_normals.double().cpu().numpy())

                    # outliers removal
                    cl, ind = fg_pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=20.)
                    CONSOLE.print("Cleaning Point Cloud...")
                    fg_pcd = fg_pcd.select_by_index(ind)

                    CONSOLE.print("Finished computing points, colors and normals.")

                    CONSOLE.print("Now computing mesh...")
                    # depth=10 should be the default value? 11 is good to (but it starts to make a big number of triangles)
                    o3d_fg_mesh, o3d_fg_densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(fg_pcd, depth=poisson_depth)

                    CONSOLE.print("Removing vertices with low densities...")
                    vertices_to_remove = o3d_fg_densities < np.quantile(o3d_fg_densities, 0.1)
                    o3d_fg_mesh.remove_vertices_by_mask(vertices_to_remove)
                else:
                    CONSOLE.print("\n[WARNING] Foreground is empty.")
                    o3d_fg_mesh = None
                
                # ---Compute background mesh---
                CONSOLE.print("\n-----Background mesh-----")
                if bg_points.shape[0] > 0:
                    CONSOLE.print("Computing points, colors and normals...")
                    bg_pcd = o3d.geometry.PointCloud()
                    bg_pcd.points = o3d.utility.Vector3dVector(bg_points.double().cpu().numpy())
                    bg_pcd.colors = o3d.utility.Vector3dVector(bg_colors.double().cpu().numpy())
                    bg_pcd.normals = o3d.utility.Vector3dVector(bg_normals.double().cpu().numpy())

                    # outliers removal
                    cl, ind = bg_pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=20.)
                    CONSOLE.print("Cleaning Point Cloud...")
                    bg_pcd = bg_pcd.select_by_index(ind)

                    CONSOLE.print("Finished computing points, colors and normals.")

                    CONSOLE.print("Now computing mesh...")
                    o3d_bg_mesh, o3d_bg_densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
                        bg_pcd, depth=poisson_depth) #, width=0, scale=1.1, linear_fit=False)  # depth=10 should be the default value? 11 is good to (but it starts to make a big number of triangles)

                    CONSOLE.print("Removing vertices with low densities...")    
                    vertices_to_remove = o3d_bg_densities < np.quantile(o3d_bg_densities, 0.005)
                    o3d_bg_mesh.remove_vertices_by_mask(vertices_to_remove)
                else:
                    CONSOLE.print("\n[WARNING] Background is empty.")
                    o3d_bg_mesh = None
                
                CONSOLE.print("Finished computing meshes.")
                CONSOLE.print("Foreground mesh:", o3d_fg_mesh)
                CONSOLE.print("Background mesh:", o3d_bg_mesh)
                
                # ---Decimate and clean meshes---
                CONSOLE.print("\n-----Decimating and cleaning meshes-----")
                for decimation_target in decimation_targets:
                    CONSOLE.print("\nProcessing decimation target:", decimation_target)
                    if decimate_mesh:
                        if o3d_fg_mesh is not None:
                            CONSOLE.print("Decimating foreground mesh...")
                            decimated_o3d_fg_mesh = o3d_fg_mesh.simplify_quadric_decimation(decimation_target)
                            CONSOLE.print("Finished decimating foreground mesh.")
                        else:
                            decimated_o3d_fg_mesh = None
                            
                        if o3d_bg_mesh is not None:                            
                            CONSOLE.print("Decimating background mesh...")
                            decimated_o3d_bg_mesh = o3d_bg_mesh.simplify_quadric_decimation(decimation_target)
                            CONSOLE.print("Finished decimating background mesh.")
                        else:
                            decimated_o3d_bg_mesh = None

                    if clean_mesh:
                        CONSOLE.print("Cleaning mesh...")
                        if decimated_o3d_fg_mesh is not None:
                            decimated_o3d_fg_mesh.remove_degenerate_triangles()
                            decimated_o3d_fg_mesh.remove_duplicated_triangles()
                            decimated_o3d_fg_mesh.remove_duplicated_vertices()
                            decimated_o3d_fg_mesh.remove_non_manifold_edges()
                        
                        if decimated_o3d_bg_mesh is not None:
                            decimated_o3d_bg_mesh.remove_degenerate_triangles()
                            decimated_o3d_bg_mesh.remove_duplicated_triangles()
                            decimated_o3d_bg_mesh.remove_duplicated_vertices()
                            decimated_o3d_bg_mesh.remove_non_manifold_edges()
                    
                    if (decimated_o3d_fg_mesh is not None) and (decimated_o3d_bg_mesh is not None):
                        CONSOLE.print("Merging foreground and background meshes.")
                        decimated_o3d_mesh = decimated_o3d_fg_mesh + decimated_o3d_bg_mesh
                        # decimated_o3d_mesh = decimated_o3d_bg_mesh
                    elif decimated_o3d_fg_mesh is not None:
                        CONSOLE.print("Using foreground mesh only, since background mesh is empty.")
                        decimated_o3d_mesh = decimated_o3d_fg_mesh
                    elif decimated_o3d_bg_mesh is not None:
                        CONSOLE.print("Using background mesh only, since foreground mesh is empty.")
                        decimated_o3d_mesh = decimated_o3d_bg_mesh
                    else:
                        raise ValueError("Both foreground and background meshes are empty. Please provide a valid bounding box for the scene.")

                    sugar_mesh_path = 'levelZZ_decimAA_depthBB.ply'
                    sugar_mesh_path = sugar_mesh_path.replace(
                        'ZZ', str(surface_level).replace('.', '')
                        ).replace(
                            'AA', str(decimation_target).replace('.', '')
                            ).replace('BB', str(poisson_depth).replace('.', ''))
                    sugar_mesh_path = os.path.join(opt.mesh_output_dir, sugar_mesh_path)
                    o3d.io.write_triangle_mesh(sugar_mesh_path, decimated_o3d_mesh, write_triangle_uvs=True, write_vertex_colors=True, write_vertex_normals=True)
                    CONSOLE.print("Mesh saved at", sugar_mesh_path)
                    all_sugar_mesh_paths.append(sugar_mesh_path)

    return all_sugar_mesh_paths


def sd_static_texture_extractor(args):
    CONSOLE = Console(width=120)
    # ====================Parameters====================
    opt = args.opt

    render_mesh_by_nvdiffrast = True

    # ====================End of parameters====================
    # Vanilla 4DGS data
    dymodelparams = args.DyModelParams
    dyoptimizationparams = args.DyOptimizationParams
    dypipelineparams = args.DyPipelineParams

    # surface_mesh_to_bind_full_path = os.path.join(coarse_checkpoint_path, args.ff_mesh_name)
    surface_mesh_to_bind_full_path = os.path.join(args.coarse_mesh_path, opt.ply_name)
    assert os.path.exists(surface_mesh_to_bind_full_path), "ply file not found!"
    CONSOLE.print(f'Loading mesh to bind to: {surface_mesh_to_bind_full_path}...')
    o3d_mesh = o3d.io.read_triangle_mesh(surface_mesh_to_bind_full_path)

    # output dir
    mesh_output_dir = args.refined_model_path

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
    aabb, saabb = None, None

    # stage2_path = os.path.join(args.refined_model_path, opt.refined_mesh_name)
    ckpt_path = os.path.join(args.refined_model_path, 'best.pt')
    assert os.path.exists(ckpt_path), f"the ckpt not found in {ckpt_path}"
    checkpoint = torch.load(ckpt_path, map_location='cuda')
    pre_iteration = checkpoint['iteration']
    CONSOLE.print(f'Resuming from iteration {pre_iteration}')
    if 'aabb' in checkpoint.keys():
        aabb = checkpoint['aabb']
    if 'saabb' in checkpoint.keys():
        saabb = checkpoint['saabb']
    state_dict = checkpoint['state_dict']
    dy_points = state_dict['_dy_points'].float().cuda()
    dy_colors = SH2RGB(state_dict['_dy_features_dc'].squeeze(dim=1)).float()

    opt.rgbfunction = opt.rgbfunction + '+hsg+deformation3'  # kplane, nerf2mesh
    pred_position = True
    sugar = SuGaR(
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

    load_result = sugar.load_state_dict(state_dict, strict=True)

    if aabb is None:
        xyz_max = nerfmodel.pcd.points.max(axis=0)
        xyz_min = nerfmodel.pcd.points.min(axis=0)
    else:
        xyz_max = aabb[0]
        xyz_min = aabb[1]
    sugar.dy_gs_predictor.deformation.deformation_net.set_aabb(xyz_max, xyz_min)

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

    sugar.eval()
    CONSOLE.print(f'SuGaR model has been initialized.')

    torch.cuda.empty_cache()

    # ====================Start export====================
    sugar.export_one_textured_mesh(mesh_output_dir, texture_size=4096, console=CONSOLE)
