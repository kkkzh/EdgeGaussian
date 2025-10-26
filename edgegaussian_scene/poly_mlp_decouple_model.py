import json
import os
import sys
import time
import cv2

import torch
import torch.nn as nn
import torch.nn.functional as F

from pytorch3d.ops import knn_points, estimate_pointcloud_normals, interpolate_face_attributes
from pytorch3d.renderer import RasterizationSettings, MeshRasterizer
from pytorch3d.renderer import TexturesUV, TexturesVertex
from pytorch3d.structures import Meshes
from pytorch3d.transforms import quaternion_apply, quaternion_invert, matrix_to_quaternion, quaternion_to_matrix, quaternion_raw_multiply
from simple_knn._C import distCUDA2

try:
    import nvdiffrast.torch as dr
    import trimesh
except:
    print("Warning nvdiffrast and trimesh don't installed!")
# import fpsample

from helper_model import getcolormodel
from helper_train import getrenderpip
from edgegaussian_scene.gs_model import FourDSHGaussianSplattingWrapper
from edgegaussian_utils.general_utils import inverse_sigmoid, safe_normalize
from edgegaussian_utils.graphics_utils import *
from edgegaussian_utils.mesh_utils import decimate_and_refine_mesh
from edgegaussian_utils.point_utils import depth_to_normal
from edgegaussian_utils.spherical_harmonics import (
    RGB2SH, SH2RGB,
)

scale_activation = torch.exp
scale_inverse_activation = torch.log
quaternion_activation = torch.nn.functional.normalize
opacity_activation = torch.sigmoid

TORCH_SCATTER = None


class SuGaR(nn.Module):
    """
    Train first frame for mesh extractor
    """
    def __init__(
        self, 
        nerfmodel: FourDSHGaussianSplattingWrapper,
        rgbfunction,
        pipeline,
        points: torch.Tensor,
        colors: torch.Tensor,
        initialize:bool=True,
        time_duration=None,
        dy_points=None,
        dy_colors=None,
        sh_levels:int=4,
        render_mesh=False,
        render_both=False,
        render_mesh_by_nvdiffrast=False,
        deformation_method=None,
        learnable_positions:bool=True,
        triangle_scale:float=2.,
        keep_track_of_knn: bool = False,
        knn_to_track: int = 16,
        freeze_gaussians=False,
        primitive_types='diamond',  # 'diamond', 'square'
        surface_mesh_to_bind=None,  # Open3D mesh
        obj_mesh_loaded_by_pytorch3d=None,
        surface_mesh_thickness=None,
        learn_surface_mesh_positions=True,
        learn_surface_mesh_opacity=True,
        learn_surface_mesh_scales=True,
        learn_surface_mesh_color=True,
        n_gaussians_per_surface_triangle=6,  # 1, 3, 4 or 6
        *args, **kwargs) -> None:
        
        super(SuGaR, self).__init__()
        
        self.nerfmodel = nerfmodel
        self.freeze_gaussians = freeze_gaussians
        self._device = "cuda"

        self.render_both = render_both
        assert (render_mesh and render_both) is False, "both render_mesh and render_both are True is not allowed!"
        self.strenderer = 'train_original_2dgs'
        self.GSRenderer, self.gaussianRasterizationSettings, self.gaussianRasterizer = getrenderpip(pipeline)

        self.glctx = None
        if render_mesh_by_nvdiffrast:
            # self.glctx = dr.RasterizeCudaContext()  # The image_size must be divisible by 8
            self.glctx = dr.RasterizeGLContext(output_db=False)
            print("RasterizeGLContext initialized!")

        self.time_duration = time_duration
        self.deformation_method = deformation_method

        if surface_mesh_to_bind is not None:
            self.binded_to_surface_mesh = True
            self.n_gaussians_per_surface_triangle = n_gaussians_per_surface_triangle

            self.learn_surface_mesh_positions = learn_surface_mesh_positions
            self.learn_surface_mesh_opacity = learn_surface_mesh_opacity
            self.learn_surface_mesh_scales = learn_surface_mesh_scales

            self._surface_mesh_faces = torch.nn.Parameter(
                torch.tensor(np.array(surface_mesh_to_bind.triangles)).to(self._device),
                requires_grad=False).to(self._device)

            if surface_mesh_thickness is None:
                surface_mesh_thickness = nerfmodel.camera_extent / 1_000_000
            self.surface_mesh_thickness = torch.nn.Parameter(
                torch.tensor(surface_mesh_thickness).to(self._device),
                requires_grad=False).to(self._device)

            print("Binding radiance cloud to surface mesh...")
            if n_gaussians_per_surface_triangle == 1:
                self.surface_triangle_circle_radius = 1. / 2. / np.sqrt(3.)
                self.surface_triangle_bary_coords = torch.tensor(
                    [[1/3, 1/3, 1/3]],
                    dtype=torch.float32,
                    device=self._device,
                )[..., None]
            elif n_gaussians_per_surface_triangle == 3:
                self.surface_triangle_circle_radius = 1. / 2. / (np.sqrt(3.) + 1.)
                self.surface_triangle_bary_coords = torch.tensor(
                    [[1/2, 1/4, 1/4],
                    [1/4, 1/2, 1/4],
                    [1/4, 1/4, 1/2]],
                    dtype=torch.float32,
                    device=self._device,
                )[..., None]
            elif n_gaussians_per_surface_triangle == 4:
                self.surface_triangle_circle_radius = 1 / (4. * np.sqrt(3.))
                self.surface_triangle_bary_coords = torch.tensor(
                    [[1/3, 1/3, 1/3],
                    [2/3, 1/6, 1/6],
                    [1/6, 2/3, 1/6],
                    [1/6, 1/6, 2/3]],
                    dtype=torch.float32,
                    device=self._device,
                )[..., None]  # n_gaussians_per_face, 3, 1
            elif n_gaussians_per_surface_triangle == 6:
                self.surface_triangle_circle_radius = 1 / (4. + 2.*np.sqrt(3.))
                self.surface_triangle_bary_coords = torch.tensor(
                    [[2/3, 1/6, 1/6],
                    [1/6, 2/3, 1/6],
                    [1/6, 1/6, 2/3],
                    [1/6, 5/12, 5/12],
                    [5/12, 1/6, 5/12],
                    [5/12, 5/12, 1/6]],
                    dtype=torch.float32,
                    device=self._device,
                )[..., None]

            v_np = np.array(surface_mesh_to_bind.vertices)
            points = torch.tensor(v_np).float().to(self._device)
            self.temp_verts = points.clone()
            self.original_verts = points.clone()

            self._points = nn.Parameter(points.requires_grad_(learn_surface_mesh_positions))
            n_st_points = len(np.array(surface_mesh_to_bind.triangles)) * n_gaussians_per_surface_triangle
            self._n_st_points = n_st_points

            assert dy_points is not None, 'dynamic gaussians is None!'
            self._dy_points = nn.Parameter(dy_points.requires_grad_(True))
            n_dy_points = len(self._dy_points)

            if not render_mesh or render_both:
                self._vertex_colors = torch.tensor(np.array(surface_mesh_to_bind.vertex_colors)).float().to(self._device)
                faces_colors = self._vertex_colors[self._surface_mesh_faces.long()]  # n_faces, 3, n_coords  [F, 3, 3]
                colors = faces_colors[:, None] * self.surface_triangle_bary_coords[None]  # n_faces, n_gaussians_per_face, 3, n_colors  [F, 1, 3, 3]
                colors = colors.sum(dim=-2)  # n_faces, n_gaussians_per_face, n_colors  [F, 1, 3]
                colors = colors.reshape(-1, 3)  # n_faces * n_gaussians_per_face, n_colors

            if not render_mesh_by_nvdiffrast:
                if obj_mesh_loaded_by_pytorch3d is not None:
                    self.original_surface_mesh = obj_mesh_loaded_by_pytorch3d.to(self._device)
                else:
                    self.original_surface_mesh = Meshes(verts=self._points, faces=self._surface_mesh_faces)

            if render_mesh:
                v_cumsum = [0]
                f_cumsum = [0]
                v_cumsum.append(v_cumsum[-1] + np.array(surface_mesh_to_bind.vertices).shape[0])
                f_cumsum.append(f_cumsum[-1] + np.array(surface_mesh_to_bind.triangles).shape[0])
                self.v_cumsum = np.array(v_cumsum)
                self.f_cumsum = np.array(f_cumsum)

                self.vertices_offsets = nn.Parameter(torch.zeros_like(points)).to(self._device)
                # torch.rand()
                # accumulate error for mesh face
                self.triangles_errors = torch.zeros_like(self._surface_mesh_faces[:, 0], dtype=torch.float32).cuda()
                self.triangles_errors_cnt = torch.zeros_like(self._surface_mesh_faces[:, 0], dtype=torch.float32).cuda()
                self.triangles_errors_id = None

        else:
            self.binded_to_surface_mesh = False
            if dy_points is None:
                st_mask = torch.randint(0, len(points), (int(len(points)/2),))
                st_points = points[st_mask]
                dy_points = points[~st_mask]
                # st_points = points
                # dy_points = points
            else:
                st_points = points
            self._points = nn.Parameter(st_points.requires_grad_(True))
            self._dy_points = nn.Parameter(dy_points.requires_grad_(True))
            n_st_points = len(self._points)
            n_dy_points = len(self._dy_points)

        # KNN information for training regularization
        self.keep_track_of_knn = keep_track_of_knn
        if keep_track_of_knn:
            self.knn_to_track = knn_to_track
            knns = knn_points(points[None], points[None], K=knn_to_track)
            self.knn_dists = knns.dists[0]
            self.knn_idx = knns.idx[0]

        # ---Tools for future meshing---
        # Primitive polygon that will be used to replace the gaussians
        self.primitive_types = primitive_types
        self._diamond_verts = torch.Tensor(
                [[0., -1., 0.], [0., 0, 1.],
                [0., 1., 0.], [0., 0., -1.]]
                ).to(self._device)
        self._square_verts = torch.Tensor(
                [[0., -1., 1.], [0., 1., 1.],
                [0., 1., -1.], [0., -1., -1.]]
                ).to(self._device)
        if primitive_types == 'diamond':
            self.primitive_verts = self._diamond_verts  # Shape (n_vertices_per_gaussian, 3)
        elif primitive_types == 'square':
            self.primitive_verts = self._square_verts  # Shape (n_vertices_per_gaussian, 3)
        self.primitive_triangles = torch.Tensor(
            [[0, 2, 1], [0, 3, 2]]
            ).to(self._device).long()  # Shape (n_triangles_per_gaussian, 3)
        self.primitive_border_edges = torch.Tensor(
            [[0, 1], [1, 2], [2, 3], [3, 0]]
            ).to(self._device).long()  # Shape (n_edges_per_gaussian, 2)
        self.n_vertices_per_gaussian = len(self.primitive_verts)
        self.n_triangles_per_gaussian = len(self.primitive_triangles)
        self.n_border_edges_per_gaussian = len(self.primitive_border_edges)
        self.triangle_scale = triangle_scale

        # Texture info
        self._texture_initialized = False
        self.verts_uv, self.faces_uv = None, None

        # Render parameters
        self.image_height = int(nerfmodel.image_height)
        self.image_width = int(nerfmodel.image_width)

        self.fov_x = nerfmodel.camera_fovx
        self.fov_y = nerfmodel.camera_fovy
        self.tanfovx = math.tan(self.fov_x * 0.5)
        self.tanfovy = math.tan(self.fov_y * 0.5)

        if not render_mesh or render_both:
            self.opacity_activation = opacity_activation
            if self.binded_to_surface_mesh and (not learn_surface_mesh_opacity):
            # if self.binded_to_surface_mesh:
                all_densities = inverse_sigmoid(0.9999 * torch.ones((n_st_points, 1), dtype=torch.float, device=self._device))
                all_dy_densities = inverse_sigmoid(0.1 * torch.ones((n_dy_points, 1), dtype=torch.float, device=self._device))
            else:
                all_densities = inverse_sigmoid(0.1 * torch.ones((n_st_points, 1), dtype=torch.float, device=self._device))
                all_dy_densities = inverse_sigmoid(0.1 * torch.ones((n_dy_points, 1), dtype=torch.float, device=self._device))

            self.all_densities = nn.Parameter(all_densities.requires_grad_(learn_surface_mesh_opacity))
            self._dy_densities = nn.Parameter(all_dy_densities.requires_grad_(True))

        # Initialize learnable radiuses
        if not render_mesh or render_both:
            self.scale_activation = scale_activation
            self.scale_inverse_activation = scale_inverse_activation
            self.quaternion_activation = quaternion_activation
            if not self.binded_to_surface_mesh:
                if dy_colors is None:
                    dist2 = torch.clamp_min(distCUDA2(points), 0.0000001)
                    st_dist2 = dist2[st_mask]
                    dy_dist2 = dist2[~st_mask]
                    # st_dist2 = dist2
                    # dy_dist2 = dist2
                else:
                    all_points = torch.cat((points, dy_points), dim=0)
                    dist2 = torch.clamp_min(distCUDA2(all_points), 0.0000001)
                    st_dist2 = dist2[:n_st_points]
                    dy_dist2 = dist2[n_st_points:]
                st_scales = torch.log(torch.sqrt(st_dist2))[..., None].repeat(1, 3)
                dy_scales = torch.log(torch.sqrt(dy_dist2))[..., None].repeat(1, 3)
                self._scales = nn.Parameter(st_scales, requires_grad=True).to(self._device)
                self._dy_scales = nn.Parameter(dy_scales, requires_grad=True).to(self._device)

                st_rotation = torch.rand((n_st_points, 4), device=self._device)
                dy_rotation = torch.rand((n_dy_points, 4), device=self._device)
                self._quaternions = nn.Parameter(st_rotation, requires_grad=True).to(self._device)
                self._dy_quaternions = nn.Parameter(dy_rotation, requires_grad=True).to(self._device)
            else:
                # First gather vertices of all triangles
                faces_verts = self._points[self._surface_mesh_faces.long()]  # n_faces, 3, n_coords

                # Then, compute initial scales
                scales = (faces_verts - faces_verts[:, [1, 2, 0]]).norm(dim=-1).min(dim=-1)[0] * self.surface_triangle_circle_radius
                scales = scales.clamp_min(0.0000001).reshape(len(faces_verts), -1, 1).expand(-1, self.n_gaussians_per_surface_triangle, 2).clone().reshape(-1, 2)
                self._scales = nn.Parameter(scale_inverse_activation(scales), requires_grad=learn_surface_mesh_scales).to(self._device)

                # We actually don't learn quaternions here, but complex numbers to encode a 2D rotation in the triangle's plane
                complex_numbers = torch.zeros(n_st_points, 2).to(self._device)
                complex_numbers[:, 0] = 1.
                self._quaternions = nn.Parameter(complex_numbers, requires_grad=learn_surface_mesh_scales).to(self._device)

                assert dy_colors is not None
                all_points = torch.cat((points, dy_points), dim=0)
                dist2 = torch.clamp_min(distCUDA2(all_points), 0.0000001)
                dy_dist2 = dist2[len(points):]
                dy_scales = torch.log(torch.sqrt(dy_dist2))[..., None].repeat(1, 3)
                self._dy_scales = nn.Parameter(dy_scales, requires_grad=True).to(self._device)
                dy_rotation = torch.rand((n_dy_points, 4), device=self._device)
                self._dy_quaternions = nn.Parameter(dy_rotation, requires_grad=True).to(self._device)

        # Initialize color features
        self.sh_levels = sh_levels
        if not self.binded_to_surface_mesh:
            self.active_sh_level = 0
            if rgbfunction is not None and 'deformation' in rgbfunction:
                nets = rgbfunction.split('+')
                params = {'static_position': False, 'static_scale': False, 'static_rotation': False, 'static_opacity': True, 'static_color': False}
                self.dy_gs_predictor = getcolormodel(nets[0], params).cuda()
                self.deformated_position = None
                if len(nets) > 1:
                    params = {'static_position': True, 'static_scale': True, 'static_rotation': True, 'static_opacity': True,
                              'static_color': False}
                    self.rgbdecoder = getcolormodel(nets[1], params).cuda()
        else:
            self.active_sh_level = sh_levels
            # Initialize deformation field
            if rgbfunction is None:
                self.rgbdecoder = None
            elif 'deformation' in rgbfunction:
                nets = rgbfunction.split('+')
                params = {'static_position': False, 'static_scale': False, 'static_rotation': False, 'static_opacity': False, 'static_color': False}
                self.dy_gs_predictor = getcolormodel(nets[0], params).cuda()
                if len(nets) > 1:
                    params = {'static_position': True, 'static_scale': True, 'static_rotation': True, 'static_opacity': True,
                              'static_color': False}
                    self.color_field = getcolormodel(nets[1], params).cuda()
                if len(nets) > 2:
                    self.pos_pred = getcolormodel(nets[2]).cuda()
                    self.deformated_position = None
            else:
                self.rgbdecoder = getcolormodel(rgbfunction).cuda()

        if not render_mesh or render_both:
            if dy_colors is None:
                st_colors = colors[st_mask]
                dy_colors = colors[~st_mask]
                # st_colors = colors
                # dy_colors = colors
            else:
                st_colors = colors
                dy_colors = dy_colors

            sh_coordinates_dc = RGB2SH(st_colors).unsqueeze(dim=1)
            self._features_dc = nn.Parameter(
                sh_coordinates_dc.to(self._device),
                requires_grad=learn_surface_mesh_color
            ).to(self._device)
            self._features_rest = nn.Parameter(
                torch.zeros(n_st_points, (sh_levels+1)**2 - 1, 3).to(self._device),
                requires_grad=learn_surface_mesh_color
            ).to(self._device)

            dy_sh_coordinates_dc = RGB2SH(dy_colors).unsqueeze(dim=1)
            self._dy_features_dc = nn.Parameter(
                dy_sh_coordinates_dc.to(self._device), requires_grad=True
            ).to(self._device)
            self._dy_features_rest = nn.Parameter(
                torch.zeros(n_dy_points, (sh_levels+1)**2 - 1, 3).to(self._device), requires_grad=True
            ).to(self._device)

        if not render_mesh:
            self.beta_mode = 'average'  # 'learnable', 'average', 'weighted_average'
            if self.beta_mode == 'learnable':
                with torch.no_grad():
                    log_beta = self.scale_activation(self._scales).mean().log().view(1,)
                self._log_beta = torch.nn.Parameter(
                    log_beta.to(self._device),
                    ).to(self._device)

        # time feature
        # init_times = (torch.rand(n_dy_points, 1, device=self.device) * 1.2 - 0.1) * (self.time_duration[1] - self.time_duration[0]) + self.time_duration[0]
        # self._trbf_center = nn.Parameter(init_times.requires_grad_(True))
        # dist_t = torch.zeros_like(init_times.contiguous(), device=self.device) + (self.time_duration[1] - self.time_duration[0]) / 5
        # self._trbf_scale = nn.Parameter(torch.log(torch.sqrt(dist_t)).to(self.device), requires_grad=True)

        # motion feature
        # point_motion = torch.zeros((n_dy_points, 9), device="cuda")
        # self._point_motion = nn.Parameter(point_motion.requires_grad_(True))
        # rotation_motion = torch.zeros((n_dy_points, 4), device="cuda")
        # self._rotation_motion = nn.Parameter(rotation_motion.requires_grad_(True))
        # color_motion = torch.zeros((n_dy_points, 3), device="cuda")
        # self._color_motion = nn.Parameter(color_motion.requires_grad_(True))

    def init_learnable_texture(self, texture):
        self._texutre = nn.Parameter(texture.requires_grad_(True))

    @property
    def device(self):
        return self._device
    
    @property
    def n_st_points(self):
        if not self.binded_to_surface_mesh:
            return len(self._points)
        else:
            return self._n_st_points

    @property
    def n_dy_points(self):
        return len(self._dy_points)

    @property
    def points(self):
        if not self.binded_to_surface_mesh:
            return self._points
        else:
            # First gather vertices of all triangles
            faces_verts = self._points[self._surface_mesh_faces.long()]  # n_faces, 3, n_coords

            # Then compute the points using barycenter coordinates in the surface triangles
            points = faces_verts[:, None] * self.surface_triangle_bary_coords[None]  # n_faces, n_gaussians_per_face, 3, n_coords
            points = points.sum(dim=-2)  # n_faces, n_gaussians_per_face, n_coords

            return points.reshape(self._n_st_points, 3)  # n_faces * n_gaussians_per_face, n_coords

    def verts_to_face_coords(self, x):
        # First gather vertices of all triangles
        faces_verts = x[self._surface_mesh_faces.long()]  # n_faces, 3, n_coords

        # Then compute the points using barycenter coordinates in the surface triangles
        points = faces_verts[:, None] * self.surface_triangle_bary_coords[None]  # n_faces, n_gaussians_per_face, 3, n_coords
        points = points.sum(dim=-2)  # n_faces, n_gaussians_per_face, n_coords

        return points.reshape(self._n_st_points, 3)  # n_faces * n_gaussians_per_face, n_coords

    @property
    def strengths(self):
        return torch.sigmoid(self.all_densities.view(-1, 1))

    @property
    def feature_dc(self):
        return self._features_dc

    @property
    def sh_coordinates(self):
        return torch.cat([self._features_dc, self._features_rest], dim=1)

    @property
    def radiuses(self):
        return torch.cat([self._quaternions, self._scales], dim=-1)[None]
    
    @property
    def scaling(self):
        if (not self.binded_to_surface_mesh) or (self.strenderer == 'train_original_2dgs'):
            scales = self.scale_activation(self._scales)
        else:
            scales = torch.cat([
                self.surface_mesh_thickness * torch.ones(len(self._scales), 1, device=self._device),
                self.scale_activation(self._scales)
            ], dim=-1)
        return scales
    
    @property
    def quaternions(self):
        if not self.binded_to_surface_mesh:
            quaternions = self._quaternions
        elif self.strenderer == 'train_original_2dgs':
            # R_3 = torch.nn.functional.normalize(self.surface_mesh.faces_normals_list()[0], dim=-1)
            deformated_surface = self.deformed_surface_mesh(True)
            R_3 = torch.nn.functional.normalize(deformated_surface.faces_normals_list()[0], dim=-1)

            # faces_verts = self._points[self._surface_mesh_faces.long()]
            new_verts = self._points + self.deformated_position
            faces_verts = new_verts[self._surface_mesh_faces.long()]
            base_R_1 = torch.nn.functional.normalize(faces_verts[:, 0] - faces_verts[:, 1], dim=-1)

            # We use the cross product for the last base axis
            base_R_2 = torch.nn.functional.normalize(torch.cross(R_3, base_R_1, dim=-1))

            # We now apply the learned 2D rotation to the base quaternion
            complex_numbers = torch.nn.functional.normalize(self._quaternions, dim=-1).view(len(self._surface_mesh_faces),
                                                                                            self.n_gaussians_per_surface_triangle,
                                                                                            2)
            R_1 = complex_numbers[..., 0:1] * base_R_1[:, None] + complex_numbers[..., 1:2] * base_R_2[:, None]
            R_2 = -complex_numbers[..., 1:2] * base_R_1[:, None] + complex_numbers[..., 0:1] * base_R_2[:, None]

            # We concatenate the three vectors to get the rotation matrix
            R = torch.cat([
                R_1[..., None],
                R_2[..., None],
                R_3[:, None, ..., None].expand(-1, self.n_gaussians_per_surface_triangle, -1, -1).clone(),
            ], dim=-1).view(-1, 3, 3)
            quaternions = matrix_to_quaternion(R)
        else:
            # We compute quaternions to enforce face normals to be the first axis of gaussians
            R_0 = torch.nn.functional.normalize(self.surface_mesh.faces_normals_list()[0], dim=-1)

            # We use the first side of every triangle as the second base axis
            faces_verts = self._points[self._surface_mesh_faces.long()]
            base_R_1 = torch.nn.functional.normalize(faces_verts[:, 0] - faces_verts[:, 1], dim=-1)

            # We use the cross product for the last base axis
            base_R_2 = torch.nn.functional.normalize(torch.cross(R_0, base_R_1, dim=-1))

            # We now apply the learned 2D rotation to the base quaternion
            complex_numbers = torch.nn.functional.normalize(self._quaternions, dim=-1).view(len(self._surface_mesh_faces),
                                                                                            self.n_gaussians_per_surface_triangle, 2)
            R_1 = complex_numbers[..., 0:1] * base_R_1[:, None] + complex_numbers[..., 1:2] * base_R_2[:, None]
            R_2 = -complex_numbers[..., 1:2] * base_R_1[:, None] + complex_numbers[..., 0:1] * base_R_2[:, None]

            # We concatenate the three vectors to get the rotation matrix
            R = torch.cat([R_0[:, None, ..., None].expand(-1, self.n_gaussians_per_surface_triangle, -1, -1).clone(),
                           R_1[..., None],
                           R_2[..., None]],
                          dim=-1).view(-1, 3, 3)
            quaternions = matrix_to_quaternion(R)

        return torch.nn.functional.normalize(quaternions, dim=-1)

    @property
    def n_new_gaussian(self):
        assert self._added_xyz is not None
        return len(self._added_xyz)

    @property
    def dy_points(self):
        return self._dy_points

    @property
    def dy_scaling(self):
        return self.scale_activation(self._dy_scales)

    @property
    def dy_quaternions(self):
        return torch.nn.functional.normalize(self._dy_quaternions, dim=-1)

    @property
    def dy_opacity(self):
        return torch.sigmoid(self._dy_densities)

    @property
    def dy_feature_dc(self):
        return self._dy_features_dc

    @property
    def dy_feature_rest(self):
        return self._dy_features_rest

    @property
    def dy_features(self):
        return torch.cat([self._dy_features_dc, self._dy_features_rest], dim=1)

    @property
    def get_trbf_center(self):
        return self._trbf_center

    @property
    def get_trbf_scale(self):
        return self.scale_activation(self._trbf_scale)

    def get_gaussian_t(self, timestamp):
        return torch.exp(-0.5 * (self.get_trbf_center - timestamp) ** 2 / self.get_trbf_scale)

    def oneupSHdegree(self):
        if self.active_sh_level < self.sh_levels:
            self.active_sh_level += 1

    @property
    def vertices(self):
        assert self.binded_to_surface_mesh is True
        return self.original_verts

    @property
    def faces(self):
        assert self.binded_to_surface_mesh is True
        return self._surface_mesh_faces

    @property
    def triangle_vertices(self):
        # Apply shift to triangle vertices
        if self.primitive_types == 'diamond':
            self.primitive_verts = self._diamond_verts
        elif self.primitive_types == 'square':
            self.primitive_verts = self._square_verts
        else:
            raise ValueError("Unknown primitive type: {}".format(self.primitive_types))
        triangle_vertices = self.primitive_verts[None]  # Shape: (1, n_vertices_per_gaussian, 3)

        # Move canonical, shifted triangles to the local gaussian space
        # We need to permute the scaling axes so that the smallest is the first
        scale_argsort = self.scaling.argsort(dim=-1)
        scale_argsort[..., 1] = (scale_argsort[..., 0] + 1) % 3
        scale_argsort[..., 2] = (scale_argsort[..., 0] + 2) % 3

        # TODO: Change for a lighter computation that does not require to compute the rotation matrices.
        # We can just permute the axes of triangle_vertices with the inverse permutation.

        # Permute scales
        scale_sort = self.scaling.gather(dim=1, index=scale_argsort)

        # Permute rotation axes
        rotation_matrices = quaternion_to_matrix(self.quaternions)
        rotation_sort = rotation_matrices.gather(dim=2, index=scale_argsort[..., None, :].expand(-1, 3, -1))
        quaternion_sort = matrix_to_quaternion(rotation_sort)

        triangle_vertices = self.points.unsqueeze(1) + quaternion_apply(
            quaternion_sort.unsqueeze(1),
            triangle_vertices * self.triangle_scale * scale_sort.unsqueeze(1))

        triangle_vertices = triangle_vertices.view(-1, 3)  # Shape: (n_pts * n_vertices_per_gaussian, 3)
        return triangle_vertices

    @property
    def triangles(self):
        triangles = self.primitive_triangles[None].expand(self.n_st_points, -1, -1).clone()  # Shape: (n_pts, n_triangles_per_gaussian, 3)
        triangles = triangles + 4 * torch.arange(len(self.points), device=self._device)[:, None,
                                    None]  # Shape: (n_pts, n_triangles_per_gaussian, 3)
        triangles = triangles.view(-1, 3)  # Shape: (n_pts * n_triangles_per_gaussian, 3)
        return triangles

    @property
    def surface_mesh(self):
        # Create a Meshes object
        surface_mesh = Meshes(
            verts=[self._points.to(self._device)],
            faces=[self._surface_mesh_faces.to(self._device)],
            textures=TexturesVertex(verts_features=self._vertex_colors[None].clamp(0, 1).to(self._device)),
            # verts_normals=[verts_normals.to(rc.device)],
            )
        return surface_mesh

    def update_texture_features(self, square_size_in_texture=2):
        features = self.sh_coordinates.view(len(self.points), -1)
        faces_uv, verts_uv, texture_img, point_idx_per_pixel = _convert_vertex_colors_to_texture(
            self,
            features,
            square_size=square_size_in_texture,
            )
        self.texture_size = texture_img.shape[0]
        self.verts_uv = verts_uv
        self.faces_uv = faces_uv
        texture_img = texture_img.view(self.texture_size, self.texture_size, -1, 3)

        self.point_idx_per_pixel = torch.nn.Parameter(point_idx_per_pixel, requires_grad=False)
        self._texture_initialized = True

    @property
    def texture_features(self):
        if not self._texture_initialized:
            self.update_texture_features()
        return self.sh_coordinates[self.point_idx_per_pixel.long()]

    @property
    def mesh(self):
        textures_uv = TexturesUV(
            maps=SH2RGB(self.texture_features[..., 0, :][None]),  # texture_img[None]),
            verts_uvs=self.verts_uv[None],
            faces_uvs=self.faces_uv[None],
            sampling_mode='nearest',
        )

        return Meshes(
            verts=[self.triangle_vertices],
            faces=[self.triangles],
            textures=textures_uv,
        )

    def splat_mesh(self, p3d_camera,
                   mode='perspective'  # 'depth' or 'perspective'
                   ):
        new_verts = self.triangle_vertices.clone().reshape(-1, self.n_vertices_per_gaussian,
                                                           3)  # Shape (n_points, n_vertices_per_gaussian, 3)
        camera_center = p3d_camera.get_camera_center().view(1, 1, 3)  # Shape (1, 1, 3)
        gaussian_centers = self.points.view(-1, 1, 3)  # Shape (n_points, 1, 3)

        n_gaussians = len(gaussian_centers)

        new_verts_in_camera_space = p3d_camera.get_world_to_view_transform().transform_points(new_verts.view(-1, 3)).reshape(n_gaussians,
                                                                                                                             -1,
                                                                                                                             3)  # Shape (n_points, n_vertices_per_gaussian, 3)
        gaussian_centers_in_camera_space = p3d_camera.get_world_to_view_transform().transform_points(gaussian_centers.view(-1, 3)).reshape(
            n_gaussians, -1, 3)  # Shape (n_points, 1, 3)

        if mode == 'depth':
            new_verts_in_camera_space[..., 2] = gaussian_centers_in_camera_space[..., 2]
        else:
            proj_dir = torch.nn.functional.normalize(gaussian_centers_in_camera_space, dim=-1)  # Shape (n_points, 1, 3)
            verts_projection = (new_verts_in_camera_space * proj_dir).sum(-1, keepdim=True)  # Shape (n_points, n_vertices_per_gaussian, 1)
            centers_projection = (gaussian_centers_in_camera_space * proj_dir).sum(-1, keepdim=True)  # Shape (n_points, 1, 1)
            new_verts_in_camera_space = (centers_projection / verts_projection) * new_verts_in_camera_space

        splatted_verts = p3d_camera.get_world_to_view_transform().inverse().transform_points(new_verts_in_camera_space.reshape(-1, 3))

        textures_uv = TexturesUV(
            maps=SH2RGB(self.texture_features[..., 0, :][None]),  # texture_img[None]),
            verts_uvs=self.verts_uv[None],
            faces_uvs=self.faces_uv[None],
            sampling_mode='nearest',
        )

        return Meshes(
            verts=[splatted_verts],
            faces=[self.triangles],
            textures=textures_uv,
        )

    def get_covariance(self, return_full_matrix=False, return_sqrt=False, inverse_scales=False):
        scaling = self.scaling
        if inverse_scales:
            scaling = 1. / scaling.clamp(min=1e-8)
        scaled_rotation = quaternion_to_matrix(self.quaternions) * scaling[:, None]
        if return_sqrt:
            return scaled_rotation
        
        cov3Dmatrix = scaled_rotation @ scaled_rotation.transpose(-1, -2)
        if return_full_matrix:
            return cov3Dmatrix
        
        cov3D = torch.zeros((cov3Dmatrix.shape[0], 6), dtype=torch.float, device=self.device)
        cov3D[:, 0] = cov3Dmatrix[:, 0, 0]
        cov3D[:, 1] = cov3Dmatrix[:, 0, 1]
        cov3D[:, 2] = cov3Dmatrix[:, 0, 2]
        cov3D[:, 3] = cov3Dmatrix[:, 1, 1]
        cov3D[:, 4] = cov3Dmatrix[:, 1, 2]
        cov3D[:, 5] = cov3Dmatrix[:, 2, 2]
        
        return cov3D

    def record_deformated_verts(self):
        self.temp_verts = (self.temp_verts + self.deformated_position).detach()

    def deformed_surface_mesh(self, pred_position):
        # vertices = self.vertices + self.vertices_offsets
        # vertices = self.vertices
        if pred_position:
            # vertices = self.vertices + self.deformated_position
            vertices = self._points + self.deformated_position
        else:
            vertices = self._points
        surface_mesh = Meshes(
            verts=[vertices.to(self._device)],
            faces=[self.faces.to(self._device)],
            # textures=TexturesVertex(verts_features=self._vertex_colors[None].clamp(0, 1).to(self._device)),
            # verts_normals=[verts_normals.to(rc.device)],
            )
        return surface_mesh

    def prune_points(self, prune_mask):
        print("WARNING! During optimization, you should use a densifier to prune low opacity points.")
        print("This function does not preserve the state of an optimizer, and sets requires_grad=False to all parameters.")
        self._points = torch.nn.Parameter(self._points[prune_mask].detach(), requires_grad=False)
        self._scales = torch.nn.Parameter(self._scales[prune_mask].detach(), requires_grad=False)
        self._quaternions = torch.nn.Parameter(self._quaternions[prune_mask].detach(), requires_grad=False)
        self._features_dc = torch.nn.Parameter(self._features_dc[prune_mask].detach(), requires_grad=False)
        self._features_rest = torch.nn.Parameter(self._features_rest[prune_mask].detach(), requires_grad=False)
        self.all_densities = torch.nn.Parameter(self.all_densities[prune_mask].detach(), requires_grad=False)
        
    def drop_low_opacity_points(self, opacity_threshold=0.5):
        mask = self.strengths[..., 0] > opacity_threshold  # 1e-3, 0.5
        self.prune_points(mask)
        
    def forward(self, **kwargs):
        pass
        
    def get_cameras_spatial_extent(self, p3d_cameras=None, return_average_xyz=False):
        radius = self.nerfmodel.camera_extent
        if return_average_xyz:
            if p3d_cameras is None:
                camera_centers = self.nerfmodel.camera_centers
            else:
                camera_centers = p3d_cameras.get_camera_center()
            avg_camera_center = camera_centers.mean(dim=0, keepdim=True)
            return radius, avg_camera_center
        else:
            return radius

    def get_smallest_axis(self, return_idx=False):
        """Returns the smallest axis of the Gaussians.

        Args:
            return_idx (bool, optional): _description_. Defaults to False.

        Returns:
            _type_: _description_
        """
        rotation_matrices = quaternion_to_matrix(self.quaternions)
        smallest_axis_idx = self.scaling.min(dim=-1)[1][..., None, None].expand(-1, 3, -1)
        smallest_axis = rotation_matrices.gather(2, smallest_axis_idx)
        if return_idx:
            return smallest_axis.squeeze(dim=2), smallest_axis_idx[..., 0, 0]
        return smallest_axis.squeeze(dim=2)

    def get_normals(self, estimate_from_points=False, neighborhood_size: int = 32):
        """Returns the normals of the Gaussians.

        Args:
            estimate_from_points (bool, optional): _description_. Defaults to False.
            neighborhood_size (int, optional): _description_. Defaults to 32.

        Returns:
            _type_: _description_
        """
        if estimate_from_points:
            normals = estimate_pointcloud_normals(
                self.points[None],  # .detach(),
                neighborhood_size=neighborhood_size,
                disambiguate_directions=True
            )[0]
        else:
            normals = self.get_smallest_axis()
        return normals

    def reset_neighbors(self, knn_to_track: int = None):
        if not hasattr(self, 'knn_to_track'):
            if knn_to_track is None:
                knn_to_track = 16
            self.knn_to_track = knn_to_track
        else:
            if knn_to_track is None:
                knn_to_track = self.knn_to_track
                # Compute KNN
        with torch.no_grad():
            self.knn_to_track = knn_to_track
            knns = knn_points(self.points[None], self.points[None], K=knn_to_track)
            self.knn_dists = knns.dists[0]
            self.knn_idx = knns.idx[0]

    def get_points_depth_in_depth_map(self, fov_camera, depth, points_in_camera_space):
        depth_view = depth.unsqueeze(0).unsqueeze(-1).permute(0, 3, 1, 2)
        pts_projections = fov_camera.get_projection_transform().transform_points(points_in_camera_space)

        factor = -1 * min(self.image_height, self.image_width)
        # todo: Parallelize these two lines with a tensor [image_width, image_height]
        pts_projections[..., 0] = factor / self.image_width * pts_projections[..., 0]
        pts_projections[..., 1] = factor / self.image_height * pts_projections[..., 1]
        pts_projections = pts_projections[..., :2].view(1, -1, 1, 2)

        map_z = torch.nn.functional.grid_sample(input=depth_view,
                                                grid=pts_projections,
                                                mode='bilinear',
                                                padding_mode='border'  # 'reflection', 'zeros'
                                                )[0, 0, :, 0]
        return map_z

    def sample_points_in_gaussians(self, num_samples, sampling_scale_factor=1., mask=None,
                                   probabilities_proportional_to_opacity=False,
                                   probabilities_proportional_to_volume=True, ):
        """Sample points in the Gaussians.

        Args:
            num_samples (_type_): _description_
            sampling_scale_factor (_type_, optional): _description_. Defaults to 1..
            mask (_type_, optional): _description_. Defaults to None.
            probabilities_proportional_to_opacity (bool, optional): _description_. Defaults to False.
            probabilities_proportional_to_volume (bool, optional): _description_. Defaults to True.

        Returns:
            _type_: _description_
        """
        if mask is None:
            scaling = self.scaling
        else:
            scaling = self.scaling[mask]

        if probabilities_proportional_to_volume:
            areas = scaling[..., 0] * scaling[..., 1] * scaling[..., 2]
        else:
            areas = torch.ones_like(scaling[..., 0])

        if probabilities_proportional_to_opacity:
            if mask is None:
                areas = areas * self.strengths.view(-1)
            else:
                areas = areas * self.strengths[mask].view(-1)
        areas = areas.abs()
        cum_probs = areas.cumsum(dim=-1) / areas.sum(dim=-1, keepdim=True)

        random_indices = torch.multinomial(cum_probs, num_samples=num_samples, replacement=True)
        if mask is not None:
            valid_indices = torch.arange(self.n_st_points, device=self.device)[mask]
            random_indices = valid_indices[random_indices]

        random_points = self.points[random_indices] + quaternion_apply(
            self.quaternions[random_indices],
            sampling_scale_factor * self.scaling[random_indices] * torch.randn_like(self.points[random_indices]))

        return random_points, random_indices

    def get_beta(self, x,
                 closest_gaussians_idx=None,
                 closest_gaussians_opacities=None,
                 densities=None,
                 opacity_min_clamp=1e-32, ):
        """_summary_

        Args:
            x (_type_): Should have shape (n_points, 3)
            closest_gaussians_idx (_type_, optional): Should have shape (n_points, n_neighbors).
                Defaults to None.
            closest_gaussians_opacities (_type_, optional): Should have shape (n_points, n_neighbors).
            densities (_type_, optional): Should have shape (n_points, ).

        Returns:
            _type_: _description_
        """
        if self.beta_mode == 'learnable':
            return torch.exp(self._log_beta).expand(len(x))

        elif self.beta_mode == 'average':
            if closest_gaussians_idx is None:
                raise ValueError("closest_gaussians_idx must be provided when using beta_mode='average'.")
            return self.scaling.min(dim=-1)[0][closest_gaussians_idx].mean(dim=1)

        elif self.beta_mode == 'weighted_average':
            if closest_gaussians_idx is None:
                raise ValueError("closest_gaussians_idx must be provided when using beta_mode='weighted_average'.")
            if closest_gaussians_opacities is None:
                raise ValueError("closest_gaussians_opacities must be provided when using beta_mode='weighted_average'.")

            min_scaling = self.scaling.min(dim=-1)[0][closest_gaussians_idx]

            # if densities is None:
            if True:
                opacities_sum = closest_gaussians_opacities.sum(dim=-1, keepdim=True)
            else:
                opacities_sum = densities.view(-1, 1)
            # weights = neighbor_opacities.clamp(min=opacity_min_clamp) / opacities_sum.clamp(min=opacity_min_clamp)
            weights = closest_gaussians_opacities / opacities_sum.clamp(min=opacity_min_clamp)

            # Three methods to handle the case where all opacities are 0.
            # Important because we need to avoid beta == 0 at all cost for these points!
            # Indeed, beta == 0. gives sdf == 0.
            # However these points are far from gaussians, so they should have a sdf != 0.

            # Method 1: Give 1-weight to closest gaussian (Not good)
            if False:
                one_at_closest_gaussian = torch.zeros(1, neighbor_opacities.shape[1], device=rc.device)
                one_at_closest_gaussian[0, 0] = 1.
                weights[opacities_sum[..., 0] == 0.] = one_at_closest_gaussian
                beta = (rc.scaling.min(dim=-1)[0][closest_gaussians_idx] * weights).sum(dim=1)

            # Method 2: Give the maximum scaling value in neighbors as beta (Not good if neighbors have low scaling)
            if False:
                beta = (min_scaling * weights).sum(dim=-1)
                mask = opacities_sum[..., 0] == 0.
                beta[mask] = min_scaling.max(dim=-1)[0][mask]

            # Method 3: Give a constant, large beta value (better control)
            if True:
                beta = (min_scaling * weights).sum(dim=-1)
                with torch.no_grad():
                    if False:
                        # Option 1: beta = camera_spatial_extent
                        beta[opacities_sum[..., 0] == 0.] = rc.get_cameras_spatial_extent()
                    else:
                        # Option 2: beta = largest min_scale in the scene
                        beta[opacities_sum[..., 0] == 0.] = min_scaling.max().detach()

            return beta

        else:
            raise ValueError("Unknown beta_mode.")

    def get_field_values(self, x, gaussian_idx=None,
                         closest_gaussians_idx=None,
                         gaussian_strengths=None,
                         gaussian_centers=None,
                         gaussian_inv_scaled_rotation=None,
                         return_sdf=True, density_threshold=1., density_factor=1.,
                         return_sdf_grad=False, sdf_grad_max_value=10.,
                         opacity_min_clamp=1e-16,
                         return_closest_gaussian_opacities=False,
                         return_beta=False, ):
        if gaussian_strengths is None:
            gaussian_strengths = self.strengths
        if gaussian_centers is None:
            gaussian_centers = self.points
        if gaussian_inv_scaled_rotation is None:
            gaussian_inv_scaled_rotation = self.get_covariance(return_full_matrix=True, return_sqrt=True, inverse_scales=True)

        if closest_gaussians_idx is None:
            closest_gaussians_idx = self.knn_idx[gaussian_idx]
        closest_gaussian_centers = gaussian_centers[closest_gaussians_idx]
        closest_gaussian_inv_scaled_rotation = gaussian_inv_scaled_rotation[closest_gaussians_idx]
        closest_gaussian_strengths = gaussian_strengths[closest_gaussians_idx]

        fields = {}

        # Compute the density field as a sum of local gaussian opacities
        # TODO: Change the normalization of the density (maybe learn the scaling parameter?)
        shift = (x[:, None] - closest_gaussian_centers)
        warped_shift = closest_gaussian_inv_scaled_rotation.transpose(-1, -2) @ shift[..., None]
        neighbor_opacities = (warped_shift[..., 0] * warped_shift[..., 0]).sum(dim=-1).clamp(min=0., max=1e8)
        neighbor_opacities = density_factor * closest_gaussian_strengths[..., 0] * torch.exp(-1. / 2 * neighbor_opacities)
        densities = neighbor_opacities.sum(dim=-1)
        fields['density'] = densities.clone()
        density_mask = densities >= 1.
        densities[density_mask] = densities[density_mask] / (densities[density_mask].detach() + 1e-12)

        if return_closest_gaussian_opacities:
            fields['closest_gaussian_opacities'] = neighbor_opacities

        if return_sdf or return_sdf_grad or return_beta:
            # --- Old way
            # beta = self.scaling.min(dim=-1)[0][closest_gaussians_idx].mean(dim=1)
            # ---New way
            beta = self.get_beta(x,
                                 closest_gaussians_idx=closest_gaussians_idx,
                                 closest_gaussians_opacities=neighbor_opacities,
                                 densities=densities,
                                 opacity_min_clamp=opacity_min_clamp,
                                 )
            clamped_densities = densities.clamp(min=opacity_min_clamp)

        if return_beta:
            fields['beta'] = beta

        # Compute the signed distance field
        if return_sdf:
            sdf_values = beta * (
                    torch.sqrt(-2. * torch.log(clamped_densities))  # TODO: Change the max=1. to something else?
                    - np.sqrt(-2. * np.log(min(density_threshold, 1.)))
            )
            fields['sdf'] = sdf_values

        # Compute the gradient of the signed distance field
        if return_sdf_grad:
            sdf_grad = neighbor_opacities[..., None] * (closest_gaussian_inv_scaled_rotation @ warped_shift)[..., 0]
            sdf_grad = sdf_grad.sum(dim=-2)
            sdf_grad = (beta / (clamped_densities * torch.sqrt(-2. * torch.log(clamped_densities))).clamp(min=opacity_min_clamp))[
                           ..., None] * sdf_grad
            fields['sdf_grad'] = sdf_grad.clamp(min=-sdf_grad_max_value, max=sdf_grad_max_value)

        return fields

    def render_image_2d_gaussian_rasterizer(
            self,
            nerf_camera,
            p3d_camera,
            depth_ratio=1.,
            verbose=[0, 0],
            bg_color_channel=None,
            sh_deg: int = None,
            sh_rotations: torch.Tensor = None,
            pred_position=False,
            render_static_only=False,
            render_dynamic_only=False,
            render_canonical=False,
            return_2d_radii=False,
            return_opacities: bool = False,
            return_colors: bool = False,
            point_colors=None,
    ):
        """Render an image using the Gaussian Splatting Rasterizer.

        Args:
            nerf_camera (Cameras, optional): _description_. Defaults to None.
            verbose (bool, optional): _description_. Defaults to False.
            bg_color (_type_, optional): _description_. Defaults to None.
            sh_deg (int, optional): _description_. Defaults to None.
            sh_rotations (torch.Tensor, optional): _description_. Defaults to None.
            return_2d_radii (bool, optional): _description_. Defaults to False.
            return_opacities (bool, optional): _description_. Defaults to False.
            return_colors (bool, optional): _description_. Defaults to False.
            point_colors (_type_, optional): _description_. Defaults to None.

        Returns:
            _type_: _description_
        """
        assert nerf_camera is not None

        if bg_color_channel is None:
            bg_color = torch.Tensor([0.0, 0.0, 0.0]).to(self._device)
        else:
            bg_color = torch.Tensor([0.0 for i in range(bg_color_channel)]).to(self._device)

        positions = self.points
        splat_opacities = self.strengths
        quaternions = self.quaternions
        scales = self.scaling

        camera_center = nerf_camera.camera_center
        raster_settings = self.gaussianRasterizationSettings(
            image_height=int(self.image_height),
            image_width=int(self.image_width),
            tanfovx=self.tanfovx,
            tanfovy=self.tanfovy,
            bg=bg_color,
            scale_modifier=1.,
            viewmatrix=nerf_camera.world_view_transform,
            projmatrix=nerf_camera.full_proj_transform,
            sh_degree=self.active_sh_level,
            campos=camera_center,
            prefiltered=False,
            debug=False
        )

        rasterizer = self.gaussianRasterizer(raster_settings=raster_settings)

        # must compute 3d convariance is gaussian renderer
        cov3D = None

        # if self.deformation_method == 'direct':
        #     # directly predict vertex position
        #     pos_delta = self.pos_pred(self.vertices, nerf_camera.timestamp)  # using world coord
        #     face_vert_delta = self.verts_to_face_coords(pos_delta)
        #     positions = positions + face_vert_delta
        #     self.deformated_position = pos_delta

        splat_colors = None
        shs = self.sh_coordinates

        if not render_static_only:
            if not render_canonical:
                if self.deformation_method == 'gs':
                    # with torch.cuda.amp.autocast(enabled=True):
                    pos_delta, rotation_delta, scale_delta, opacity_delta, sh_delta = self.pos_pred(self.dy_points.detach(),
                                                                                                    nerf_camera.timestamp, pred_rot=True,
                                                                                                    pred_sca=True, pred_opa=True,
                                                                                                    pred_shs=False)
                    dy_points = self.dy_points + pos_delta.float()
                    self.deformated_position = pos_delta.float()
                    dy_scaling = self.scale_activation(self._dy_scales + scale_delta.float())
                    dy_quaternions = self.quaternion_activation(self._dy_quaternions + rotation_delta.float(), dim=-1)
                    dy_opacity = self.opacity_activation(self._dy_densities + opacity_delta.float())
            else:
                dy_points = self.dy_points
                dy_scaling = self.dy_scaling
                dy_quaternions = self.dy_quaternions
                dy_opacity = self.dy_opacity

            positions = torch.cat((positions, dy_points), dim=0)
            splat_opacities = torch.cat((splat_opacities, dy_opacity), dim=0)
            scales = torch.cat((scales, dy_scaling), dim=0)
            quaternions = torch.cat((quaternions, dy_quaternions), dim=0)
            shs = torch.cat((shs, self.dy_features), dim=0)

        if render_dynamic_only:
            positions = self.dy_points
            splat_opacities = self.dy_opacity
            scales = self.dy_scaling
            quaternions = self.dy_quaternions
            shs = self.dy_features

        # Create zero tensor. We will use it to make pytorch return gradients of the 2D (screen-space) means
        screenspace_points = torch.zeros_like(positions, dtype=positions.dtype, requires_grad=True, device=self._device) + 0
        if return_2d_radii:
            try:
                screenspace_points.retain_grad()
            except:
                print("WARNING: return_2d_radii is True, but failed to retain grad of screenspace_points!")
                pass
        means2D = screenspace_points

        rendered_image, radii, allmap = rasterizer(
            means3D=positions,
            means2D=means2D,
            shs=shs,
            colors_precomp=splat_colors,
            opacities=splat_opacities,
            scales=scales,
            rotations=quaternions,
            cov3D_precomp=cov3D
        )

        # additional regularizations
        render_alpha = allmap[1:2]

        # get normal map
        # transform normal from view space to world space
        render_normal = allmap[2:5]
        render_normal = (render_normal.permute(1, 2, 0) @ (nerf_camera.world_view_transform[:3, :3].T)).permute(2, 0, 1)

        # get median depth map
        render_depth_median = allmap[5:6]
        render_depth_median = torch.nan_to_num(render_depth_median, 0, 0)

        # get expected depth map
        render_depth_expected = allmap[0:1]
        render_depth_expected = (render_depth_expected / render_alpha)
        render_depth_expected = torch.nan_to_num(render_depth_expected, 0, 0)

        # get depth distortion map
        render_dist = allmap[6:7]

        # psedo surface attributes
        # surf depth is either median or expected by setting depth_ratio to 1 or 0
        # for bounded scene, use median depth, i.e., depth_ratio = 1;
        # for unbounded scene, use expected depth, i.e., depth_ration = 0, to reduce disk anliasing.
        surf_depth = render_depth_expected * (1 - depth_ratio) + depth_ratio * render_depth_median

        # assume the depth points form the 'surface' and generate psudo surface normal for regularizations.
        surf_normal = depth_to_normal(nerf_camera, surf_depth)
        surf_normal = surf_normal.permute(2, 0, 1)
        # remember to multiply with accum_alpha since render_normal is unnormalized.
        surf_normal = surf_normal * render_alpha.detach()

        if not (return_2d_radii or return_opacities or return_colors):
            return rendered_image

        else:
            outputs = {
                "image": rendered_image,
                "visibility_filter": radii > 0,
                "radii": radii,
                "viewspace_points": screenspace_points,
                'alpha': render_alpha,
                'normal': render_normal,
                'dist': render_dist,
                'depth': surf_depth,
                'surf_normal': surf_normal,
            }
            if return_opacities:
                outputs["opacities"] = splat_opacities

            return outputs

    def render_image_3d_gaussian_rasterizer(
            self,
            nerf_camera,
            p3d_camera,
            time_idx,
            iteration,
            depth_ratio=1.,
            verbose=[0, 0],
            bg_color_channel=None,
            sh_deg: int = None,
            sh_rotations: torch.Tensor = None,
            pred_position=False,
            pred_st_color=False,
            render_static_only=False,
            render_dynamic_only=False,
            render_canonical=False,
            return_2d_radii=False,
            return_opacities: bool = False,
            return_colors: bool = False,
            return_dynamic_gs=False,
            point_colors=None,
    ):
        """Render an image using the Gaussian Splatting Rasterizer.
        """
        assert nerf_camera is not None

        if bg_color_channel is None:
            bg_color = torch.Tensor([0.0, 0.0, 0.0]).to(self._device)
        else:
            bg_color = torch.Tensor([0.0 for i in range(bg_color_channel)]).to(self._device)

        camera_center = nerf_camera.camera_center
        raster_settings = self.gaussianRasterizationSettings(
            image_height=int(self.image_height),
            image_width=int(self.image_width),
            tanfovx=self.tanfovx,
            tanfovy=self.tanfovy,
            bg=bg_color,
            scale_modifier=1.,
            viewmatrix=nerf_camera.world_view_transform,
            projmatrix=nerf_camera.full_proj_transform,
            sh_degree=self.active_sh_level,
            sh_degree_t=0,
            campos=camera_center,
            timestamp=nerf_camera.timestamp,
            time_duration=self.time_duration[1] - self.time_duration[0],
            rot_4d=False,
            gaussian_dim=3,
            force_sh_3d=True,
            prefiltered=False,
            debug=False
        )

        rasterizer = self.gaussianRasterizer(raster_settings=raster_settings)

        positions = self.points
        if self.binded_to_surface_mesh and pred_position:
            pos_delta = self.pos_pred(self.vertices)
            mean3D_delta = self.verts_to_face_coords(pos_delta)
            positions = positions + mean3D_delta
            self.deformated_position = pos_delta

        splat_opacities = self.strengths
        quaternions = self.quaternions
        scales = self.scaling
        shs = self.sh_coordinates

        # must compute 3d convariance and color in gaussian renderer
        cov3D = None
        splat_colors = None

        timestamp = (nerf_camera.timestamp - self.time_duration[0]) / (self.time_duration[1] - self.time_duration[0])
        if pred_st_color:
            quantize_timestamp = math.floor(timestamp / 0.1) * 0.1
            time_st = torch.full((self.n_st_points, 1), quantize_timestamp, device=self.device)
            _, _, _, _, shs, _ = self.rgbdecoder(self.points.detach(), self._scales, self._quaternions, self.all_densities, shs, time_st)

        if not render_static_only:
            if not render_canonical:
                if self.deformation_method == 'ingp':
                    # with torch.cuda.amp.autocast(enabled=True):
                    pos_delta, rotation_delta, scale_delta, opacity_delta, sh_delta = self.dy_gs_predictor(self.dy_points.detach(),
                                                                                                           nerf_camera.timestamp,
                                                                                                           pred_xyz=True,
                                                                                                           pred_rot=True,
                                                                                                           pred_sca=True,
                                                                                                           pred_opa=False,
                                                                                                           pred_shs=True)
                    dy_points = self.dy_points + pos_delta.float()
                    dy_scales_d = self._dy_scales + scale_delta.float()
                    dy_scaling = self.scale_activation(dy_scales_d)
                    dy_quaternions = self.quaternion_activation(self._dy_quaternions + rotation_delta.float(), dim=-1)
                    # dy_opacity = self.opacity_activation(self._dy_densities + opacity_delta.float())
                    # dy_opacity = self.dy_opacity * torch.sigmoid(10 * opacity_delta)
                    dy_opacity = self.dy_opacity
                    dy_shs = self.dy_features + sh_delta.reshape([self.n_dy_points, 16, 3]).float()
                elif self.deformation_method == 'polymlp':
                    # pointtimes = torch.ones((self.n_dy_points, 1), dtype=positions.dtype, requires_grad=False, device="cuda") + 0
                    pos_delta, rotation_delta, scale_delta, opacity_delta, sh_delta = self.dy_gs_predictor(self.dy_points.detach(),
                                                                                                           self.get_trbf_center, time_idx,
                                                                                                           pred_rot=True, pred_sca=False,
                                                                                                           pred_opa=True, pred_shs=False)
                    feature_t = self.get_gaussian_t(nerf_camera.timestamp)
                    dy_points = self.dy_points + (self._point_motion[:, 0:3] * feature_t + self._point_motion[:, 3:6] * feature_t**2 + self._point_motion[:, 6:9] * feature_t**3) + pos_delta
                    feature_t = feature_t.detach()
                    dy_quaternions = self.quaternion_activation(self._dy_quaternions + feature_t * self._rotation_motion + rotation_delta, dim=-1)
                    # dy_scaling = self.scale_activation(self._dy_scales + feature_t * self._color_motion + scale_delta.float())
                    dy_scaling = self.dy_scaling
                    dy_opacity = self.dy_opacity
                    # dy_shs = self.dy_features + (feature_t * self._color_motion).reshape([self.n_dy_points, 16, 3]) + sh_delta.reshape([self.n_dy_points, 16, 3])
                    dy_shs = torch.cat((self._dy_features_dc, self.opacity_activation(opacity_delta).unsqueeze(-1) * self.dy_feature_rest), dim=1)
                    # dy_shs = self.dy_features
                elif self.deformation_method == 'poly':
                    feature_t = self.get_gaussian_t(nerf_camera.timestamp)
                    dy_points = self.dy_points + (self._point_motion[:, 0:3] * feature_t + self._point_motion[:, 3:6] * feature_t**2 + self._point_motion[:, 6:9] * feature_t**3)
                    dy_quaternions = self.quaternion_activation(self._dy_quaternions + feature_t * self._rotation_motion, dim=-1)
                    dy_shs = self.dy_features + (feature_t * self._color_motion).reshape([self.n_dy_points, 16, 3])
                    dy_scaling = self.dy_scaling
                    dy_opacity = self.dy_opacity
                elif self.deformation_method == 'gp':
                    noise = torch.normal(mean=0, std=1, size=(self.n_dy_points, 3), device=self.device) * 0.01 * (1 - min(1, iteration / 10000))
                    noised_xyz = self.dy_points.detach() + noise
                    pos_rot_delta, opa_delta = self.dy_gs_predictor(noised_xyz, self._point_motion, nerf_camera.timestamp)
                    dy_points = self.dy_points + pos_rot_delta[:, :3]
                    dy_quaternions = self.quaternion_activation(quaternion_raw_multiply(self._dy_quaternions, pos_rot_delta[:, 3:]), dim=-1)
                    dy_scaling = self.dy_scaling
                    dy_opacity = self.dy_opacity * torch.sigmoid(10 * opa_delta)
                    dy_shs = self.dy_features
                elif self.deformation_method == 'hex':
                    time_t = torch.full((self.n_dy_points, 1), timestamp, device=self.device)
                    dy_points, dy_scales_d, dy_quaternions, dy_opacity, dy_shs, dx = self.dy_gs_predictor(self.dy_points,
                                                                                                          self._dy_scales,
                                                                                                          self._dy_quaternions,
                                                                                                          self._dy_densities,
                                                                                                          self.dy_features,
                                                                                                          time_t)
                    dy_scaling = self.scale_activation(dy_scales_d)
                    dy_quaternions = self.quaternion_activation(dy_quaternions)
                    dy_opacity = self.opacity_activation(dy_opacity)
                else:
                    print('deformation method not impl!')
                    sys.exit(0)
            else:
                dy_points = self.dy_points
                dy_scaling = self.dy_scaling
                dy_quaternions = self.dy_quaternions
                dy_opacity = self.dy_opacity
                dy_shs = self.dy_features

            if render_dynamic_only:
                positions = dy_points
                splat_opacities = dy_opacity
                scales = dy_scaling
                quaternions = dy_quaternions
                shs = dy_shs
            else:
                positions = torch.cat((positions, dy_points), dim=0)
                splat_opacities = torch.cat((splat_opacities, dy_opacity), dim=0)
                scales = torch.cat((scales, dy_scaling), dim=0)
                quaternions = torch.cat((quaternions, dy_quaternions), dim=0)
                shs = torch.cat((shs, dy_shs), dim=0)

        # Create zero tensor. We will use it to make pytorch return gradients of the 2D (screen-space) means
        screenspace_points = torch.zeros_like(positions, dtype=positions.dtype, requires_grad=True, device=self._device) + 0
        if return_2d_radii:
            try:
                screenspace_points.retain_grad()
            except:
                print("WARNING: return_2d_radii is True, but failed to retain grad of screenspace_points!")
                pass
        means2D = screenspace_points

        rendered_image, radii, depth, alpha, covs_com = rasterizer(
            means3D=positions,
            means2D=means2D,
            shs=shs,
            colors_precomp=splat_colors,
            opacities=splat_opacities,
            scales=scales,
            rotations=quaternions,
            cov3D_precomp=cov3D,
            ts=None,
            scales_t=None,
            rotations_r=None
        )

        if not (return_2d_radii or return_opacities or return_colors):
            return rendered_image

        else:
            outputs = {
                "image": rendered_image,
                "visibility_filter": radii > 0,
                "radii": radii,
                "viewspace_points": screenspace_points,
                'alpha': alpha,
                'normal': None,
                'dist': None,
                'depth': depth,
                'surf_normal': None,
            }
            if return_dynamic_gs:
                outputs['dy_points'] = dy_points
                outputs['dy_scaling'] = dy_scaling
                outputs['dy_quaternions'] = dy_quaternions
                outputs['dy_opacity'] = dy_opacity
                outputs['dy_shs'] = dy_shs
                outputs['dy_scales'] = dy_scales_d
                outputs['dx'] = dx
                outputs['all_points'] = positions
            if return_opacities:
                outputs["opacities"] = splat_opacities

            return outputs

    def dynamic_gaussian_rasterizer(
            self,
            nerf_camera,
            p3d_camera,
            time_idx,
            iteration,
            depth_ratio=1.,
            verbose=[0, 0],
            bg_color=None,
            sh_deg: int = None,
            sh_rotations: torch.Tensor = None,
            pred_position=False,
            pred_st_color=False,
            render_static_only=False,
            render_dynamic_only=False,
            render_canonical=False,
            return_2d_radii=False,
            return_opacities: bool = False,
            return_colors: bool = False,
            return_dynamic_gs=False,
            point_colors=None,
    ):
        """Render an image using the Gaussian Splatting Rasterizer.
        """
        assert nerf_camera is not None

        # Create zero tensor. We will use it to make pytorch return gradients of the 2D (screen-space) means
        screenspace_points = torch.zeros_like(self.dy_points, dtype=self.dy_points.dtype, requires_grad=True, device=self._device) + 0

        torch.cuda.synchronize()
        t0 = time.time()

        raster_settings = self.gaussianRasterizationSettings(
            image_height=int(self.image_height),
            image_width=int(self.image_width),
            tanfovx=self.tanfovx,
            tanfovy=self.tanfovy,
            bg=bg_color,
            scale_modifier=1.,
            viewmatrix=nerf_camera.world_view_transform,
            projmatrix=nerf_camera.full_proj_transform,
            sh_degree=self.active_sh_level,
            campos=nerf_camera.camera_center,
            prefiltered=False,
            debug=False
        )

        rasterizer = self.gaussianRasterizer(raster_settings=raster_settings)

        positions = self.dy_points
        scales = self.dy_scaling
        quaternions = self.dy_quaternions
        splat_opacities = self.dy_opacity
        shs = self.dy_features

        # must compute 3d convariance and color in gaussian renderer
        cov3D = None
        splat_colors = None

        # timestamp = (nerf_camera.timestamp - self.time_duration[0]) / (self.time_duration[1] - self.time_duration[0])
        # time_t = torch.full((self.n_dy_points, 1), timestamp, device=self.device)
        # positions, dy_scales_d, dy_quaternions, dy_opacity, shs, dx = self.dy_gs_predictor(self.dy_points,
        #                                                                                                   self._dy_scales,
        #                                                                                                   self._dy_quaternions,
        #                                                                                                   self._dy_densities,
        #                                                                                                   self.dy_features,
        #                                                                                                   time_t)
        # scales = self.scale_activation(dy_scales_d)
        # quaternions = self.quaternion_activation(dy_quaternions)
        # splat_opacities = self.opacity_activation(dy_opacity)

        means2D = screenspace_points
        rendered_image, alpha = rasterizer(
            means3D=positions,
            means2D=means2D,
            shs=shs,
            colors_precomp=splat_colors,
            opacities=splat_opacities,
            scales=scales,
            rotations=quaternions,
            cov3D_precomp=cov3D
        )
        torch.cuda.synchronize()
        duration = time.time() - t0

        outputs = {
            "image": rendered_image,
            'alpha': alpha,
            'duration': duration,
        }

        return outputs

    def render_image_mini_splatting(
            self,
            nerf_camera,
            p3d_camera,
            time_idx,
            iteration,
            depth_ratio=1.,
            verbose=[0, 0],
            bg_color_channel=None,
            sh_deg: int = None,
            sh_rotations: torch.Tensor = None,
            pred_position=False,
            pred_st_color=False,
            render_static_only=False,
            render_dynamic_only=False,
            render_canonical=False,
            return_2d_radii=False,
            return_opacities: bool = False,
            return_colors: bool = False,
            return_dynamic_gs=False,
            point_colors=None,
    ):

        assert nerf_camera is not None

        if bg_color_channel is None:
            bg_color = torch.Tensor([0.0, 0.0, 0.0]).to(self._device)
        else:
            bg_color = torch.Tensor([0.0 for i in range(bg_color_channel)]).to(self._device)

        positions = self.points
        splat_opacities = self.strengths
        quaternions = self.quaternions
        scales = self.scaling

        camera_center = nerf_camera.camera_center
        raster_settings = self.gaussianRasterizationSettings(
            image_height=int(self.image_height),
            image_width=int(self.image_width),
            tanfovx=self.tanfovx,
            tanfovy=self.tanfovy,
            bg=bg_color,
            scale_modifier=1.,
            viewmatrix=nerf_camera.world_view_transform,
            projmatrix=nerf_camera.full_proj_transform,
            sh_degree=self.active_sh_level,
            sh_degree_t=None,
            campos=camera_center,
            timestamp=None,
            time_duration=None,
            rot_4d=None,
            gaussian_dim=None,
            force_sh_3d=None,
            prefiltered=False,
            debug=False
        )

        rasterizer = self.gaussianRasterizer(raster_settings=raster_settings)

        # must compute 3d convariance is gaussian renderer
        cov3D = None

        # if self.deformation_method == 'direct':
        #     # directly predict vertex position
        #     pos_delta = self.pos_pred(self.vertices, nerf_camera.timestamp)  # using world coord
        #     face_vert_delta = self.verts_to_face_coords(pos_delta)
        #     positions = positions + face_vert_delta
        #     self.deformated_position = pos_delta

        splat_colors = None
        shs = self.sh_coordinates

        if pred_st_color:
            sh_delta = self.rgbdecoder(self.points.detach(), nerf_camera.timestamp)
            if sh_delta.shape[1] > 1:
                shs = shs + sh_delta.reshape([self.n_st_points, 16, 3])
            else:
                shs = torch.cat((self._features_dc, self._features_rest * sh_delta.unsqueeze(-1)), dim=1)

        if not render_static_only:
            if not render_canonical:
                if self.deformation_method == 'ingp':
                    # with torch.cuda.amp.autocast(enabled=True):
                    pos_delta, rotation_delta, scale_delta, opacity_delta, sh_delta = self.dy_gs_predictor(self.dy_points.detach(),
                                                                                                           nerf_camera.timestamp,
                                                                                                           pred_xyz=True,
                                                                                                           pred_rot=True,
                                                                                                           pred_sca=True,
                                                                                                           pred_opa=False,
                                                                                                           pred_shs=True)
                    dy_points = self.dy_points + pos_delta.float()
                    self.deformated_position = pos_delta.float()
                    dy_scales_d = self._dy_scales + scale_delta.float()
                    dy_scaling = self.scale_activation(dy_scales_d)

                    dy_quaternions = self.quaternion_activation(self._dy_quaternions + rotation_delta.float(), dim=-1)
                    # dy_opacity = self.opacity_activation(self._dy_densities + opacity_delta.float())
                    # dy_opacity = self.dy_opacity * torch.sigmoid(10 * opacity_delta)
                    dy_opacity = self.dy_opacity
                    dy_shs = self.dy_features + sh_delta.reshape([self.n_dy_points, 16, 3]).float()
                elif self.deformation_method == 'polymlp':
                    # pointtimes = torch.ones((self.n_dy_points, 1), dtype=positions.dtype, requires_grad=False, device="cuda") + 0
                    pos_delta, rotation_delta, scale_delta, opacity_delta, sh_delta = self.dy_gs_predictor(self.dy_points.detach(),
                                                                                                           self.get_trbf_center, time_idx,
                                                                                                           pred_rot=True, pred_sca=False,
                                                                                                           pred_opa=True, pred_shs=False)
                    feature_t = self.get_gaussian_t(nerf_camera.timestamp)
                    dy_points = self.dy_points + (self._point_motion[:, 0:3] * feature_t + self._point_motion[:, 3:6] * feature_t**2 + self._point_motion[:, 6:9] * feature_t**3) + pos_delta
                    feature_t = feature_t.detach()
                    dy_quaternions = self.quaternion_activation(self._dy_quaternions + feature_t * self._rotation_motion + rotation_delta, dim=-1)
                    # dy_scaling = self.scale_activation(self._dy_scales + feature_t * self._color_motion + scale_delta.float())
                    dy_scaling = self.dy_scaling
                    dy_opacity = self.dy_opacity
                    # dy_shs = self.dy_features + (feature_t * self._color_motion).reshape([self.n_dy_points, 16, 3]) + sh_delta.reshape([self.n_dy_points, 16, 3])
                    dy_shs = torch.cat((self._dy_features_dc, self.opacity_activation(opacity_delta).unsqueeze(-1) * self.dy_feature_rest), dim=1)
                    # dy_shs = self.dy_features
                elif self.deformation_method == 'poly':
                    feature_t = self.get_gaussian_t(nerf_camera.timestamp)
                    dy_points = self.dy_points + (self._point_motion[:, 0:3] * feature_t + self._point_motion[:, 3:6] * feature_t**2 + self._point_motion[:, 6:9] * feature_t**3)
                    dy_quaternions = self.quaternion_activation(self._dy_quaternions + feature_t * self._rotation_motion, dim=-1)
                    dy_shs = self.dy_features + (feature_t * self._color_motion).reshape([self.n_dy_points, 16, 3])
                    dy_scaling = self.dy_scaling
                    dy_opacity = self.dy_opacity
                elif self.deformation_method == 'gp':
                    noise = torch.normal(mean=0, std=1, size=(self.n_dy_points, 3), device=self.device) * 0.01 * (1 - min(1, iteration / 10000))
                    noised_xyz = self.dy_points.detach() + noise
                    pos_rot_delta, opa_delta = self.dy_gs_predictor(noised_xyz, self._point_motion, nerf_camera.timestamp)
                    dy_points = self.dy_points + pos_rot_delta[:, :3]
                    dy_quaternions = self.quaternion_activation(quaternion_raw_multiply(self._dy_quaternions, pos_rot_delta[:, 3:]), dim=-1)
                    dy_scaling = self.dy_scaling
                    dy_opacity = self.dy_opacity * torch.sigmoid(10 * opa_delta)
                    dy_shs = self.dy_features
                elif self.deformation_method == 'hex':
                    time_t = torch.full((self.n_dy_points, 1), nerf_camera.timestamp, device=self.device)
                    dy_points, dy_scales_d, dy_quaternions, dy_opacity, dy_shs, dx = self.dy_gs_predictor(self.dy_points,
                                                                                                          self._dy_scales,
                                                                                                          self._dy_quaternions,
                                                                                                          self._dy_densities,
                                                                                                          self.dy_features,
                                                                                                          time_t)
                    dy_scaling = self.scale_activation(dy_scales_d)
                    dy_quaternions = self.quaternion_activation(dy_quaternions)
                    dy_opacity = self.opacity_activation(dy_opacity)
                else:
                    print('deformation method not impl!')
                    sys.exit(0)
            else:
                dy_points = self.dy_points
                dy_scaling = self.dy_scaling
                dy_quaternions = self.dy_quaternions
                dy_opacity = self.dy_opacity
                dy_shs = self.dy_features

            if render_dynamic_only:
                positions = dy_points
                splat_opacities = dy_opacity
                scales = dy_scaling
                quaternions = dy_quaternions
                shs = dy_shs
            else:
                positions = torch.cat((positions, dy_points), dim=0)
                splat_opacities = torch.cat((splat_opacities, dy_opacity), dim=0)
                scales = torch.cat((scales, dy_scaling), dim=0)
                quaternions = torch.cat((quaternions, dy_quaternions), dim=0)
                shs = torch.cat((shs, dy_shs), dim=0)

        # Create zero tensor. We will use it to make pytorch return gradients of the 2D (screen-space) means
        screenspace_points = torch.zeros_like(positions, dtype=positions.dtype, requires_grad=True, device=self._device) + 0
        if return_2d_radii:
            try:
                screenspace_points.retain_grad()
            except:
                print("WARNING: return_2d_radii is True, but failed to retain grad of screenspace_points!")
                pass
        means2D = screenspace_points

        rendered_image, radii, depth, alpha, covs_com, accum_weights_ptr, accum_weights_count, accum_max_count = rasterizer(
            means3D=positions,
            means2D=means2D,
            shs=shs,
            colors_precomp=splat_colors,
            opacities=splat_opacities,
            scales=scales,
            rotations=quaternions,
            cov3D_precomp=cov3D
        )

        if not (return_2d_radii or return_opacities or return_colors):
            return rendered_image

        else:
            outputs = {
                "image": rendered_image,
                "visibility_filter": radii > 0,
                "radii": radii,
                "viewspace_points": screenspace_points,
                'alpha': alpha,
                'depth': depth,
                "accum_weights": accum_weights_ptr,
                "area_proj": accum_weights_count,
                "area_max": accum_max_count,
            }
            if return_dynamic_gs:
                outputs['dy_points'] = dy_points
                outputs['dy_scaling'] = dy_scaling
                outputs['dy_quaternions'] = dy_quaternions
                outputs['dy_opacity'] = dy_opacity
                outputs['dy_shs'] = dy_shs
                outputs['dy_scales'] = dy_scales_d
                outputs['dx'] = dx
                outputs['all_points'] = positions
            if return_opacities:
                outputs["opacities"] = splat_opacities

            return outputs

    def render_addition_rasterizer(
            self,
            nerf_camera,
            p3d_camera,
            gsRS,
            gsRasterizer,
            rast_color,
            dy_points,
            dy_scaling,
            dy_quaternions,
            dy_opacity,
            dy_shs,
            render_canonical=False,
            bg_color_channel=None,
            return_2d_radii=False,
    ):
        assert nerf_camera is not None

        if bg_color_channel is None:
            bg_color = torch.Tensor([0.0, 0.0, 0.0]).to(self._device)
        else:
            bg_color = torch.Tensor([0.0 for i in range(bg_color_channel)]).to(self._device)

        camera_center = p3d_camera.get_camera_center()

        raster_settings = gsRS(
            image_height=int(self.image_height),
            image_width=int(self.image_width),
            tanfovx=self.tanfovx,
            tanfovy=self.tanfovy,
            bg=bg_color,
            scale_modifier=1.,
            viewmatrix=nerf_camera.world_view_transform,
            projmatrix=nerf_camera.full_proj_transform,
            sh_degree=self.active_sh_level,
            sh_degree_t=0,
            campos=camera_center,
            timestamp=nerf_camera.timestamp,
            time_duration=self.time_duration[1] - self.time_duration[0],
            rot_4d=False,
            gaussian_dim=3,
            force_sh_3d=True,
            prefiltered=False,
            debug=False
        )

        rasterizer = gsRasterizer(raster_settings=raster_settings)

        cov3D = None

        splat_colors = None

        if render_canonical:
            positions = self.dy_points
            scales = self.dy_scaling
            quaternions = self.dy_quaternions
            splat_opacities = self.dy_opacity
            shs = self.dy_features
        else:
            positions = dy_points
            scales = dy_scaling
            quaternions = dy_quaternions
            splat_opacities = dy_opacity
            shs = dy_shs

        # Create zero tensor. We will use it to make pytorch return gradients of the 2D (screen-space) means
        screenspace_points = torch.zeros_like(positions, dtype=positions.dtype, requires_grad=True, device=self.device) + 0
        if return_2d_radii:
            try:
                screenspace_points.retain_grad()
            except:
                print("WARNING: return_2d_radii is True, but failed to retain grad of screenspace_points!")
                pass
        means2D = screenspace_points

        rendered_image, radii, depth, alpha, covs_com = rasterizer(
            means3D=positions,
            means2D=means2D,
            shs=shs,
            colors_precomp=splat_colors,
            # bg_2d=rast_color,
            opacities=splat_opacities,
            scales=scales,
            rotations=quaternions,
            cov3D_precomp=cov3D,
            ts=None,
            scales_t=None,
            rotations_r=None
        )

        outputs = {
            "image": rendered_image,
            "visibility_filter": radii > 0,
            "radii": radii,
            "viewspace_points": screenspace_points,
            "depth": depth,
            "opacities": splat_opacities,
            "alpha": alpha
        }

        return outputs

    def render_static_by_2dgs_rasterizer(
            self,
            nerf_camera,
            p3d_camera,
            gsRS,
            gsRasterizer,
            pred_position=False,
            bg_color_channel=None,
            return_2d_radii=False,
    ):
        assert nerf_camera is not None

        if bg_color_channel is None:
            bg_color = torch.Tensor([0.0, 0.0, 0.0]).to(self._device)
        else:
            bg_color = torch.Tensor([0.0 for i in range(bg_color_channel)]).to(self._device)

        camera_center = p3d_camera.get_camera_center()

        raster_settings = gsRS(
            image_height=int(self.image_height),
            image_width=int(self.image_width),
            tanfovx=self.tanfovx,
            tanfovy=self.tanfovy,
            bg=bg_color,
            scale_modifier=1.,
            viewmatrix=nerf_camera.world_view_transform,
            projmatrix=nerf_camera.full_proj_transform,
            sh_degree=self.active_sh_level,
            campos=camera_center,
            prefiltered=False,
            debug=False
        )

        rasterizer = gsRasterizer(raster_settings=raster_settings)

        positions = self.points
        if self.binded_to_surface_mesh and pred_position:
            pos_delta = self.pos_pred(self.vertices)
            mean3D_delta = self.verts_to_face_coords(pos_delta)
            positions = positions + mean3D_delta
            self.deformated_position = pos_delta

        splat_opacities = self.strengths
        quaternions = self.quaternions
        scales = self.scaling
        shs = self.sh_coordinates

        cov3D = None
        splat_colors = None

        # Create zero tensor. We will use it to make pytorch return gradients of the 2D (screen-space) means
        screenspace_points = torch.zeros_like(positions, dtype=positions.dtype, requires_grad=True, device=self.device) + 0
        if return_2d_radii:
            try:
                screenspace_points.retain_grad()
            except:
                print("WARNING: return_2d_radii is True, but failed to retain grad of screenspace_points!")
                pass
        means2D = screenspace_points

        rendered_image, radii, allmap = rasterizer(
            means3D=positions,
            means2D=means2D,
            shs=shs,
            colors_precomp=splat_colors,
            opacities=splat_opacities,
            scales=scales,
            rotations=quaternions,
            cov3D_precomp=cov3D
        )

        outputs = {
            "image": rendered_image,
            "visibility_filter": radii > 0,
            "radii": radii,
            "viewspace_points": screenspace_points,
            "depth": None,
            "opacities": splat_opacities,
            "alpha": None
        }

        return outputs

    def render_image_nvdiffrast(self, nerf_camera, p3d_camera, bg_color=None, pred_position=False, shading='full'):
        if pred_position:
            pos_delta = self.pos_pred(self.vertices)
            vertices = self._points + pos_delta
            self.deformated_position = pos_delta
        else:
            vertices = self._points + self.deformated_position  # updated in gs rasterizer

        mvp = nerf_camera.full_proj_transform
        h, w = nerf_camera.image_height, nerf_camera.image_width

        if nerf_camera.ray_d is None:
            _, ray_d = nerf_camera.compute_rays()
        else:
            ray_d = nerf_camera.ray_d
        rays_d = ray_d.contiguous().view(w * h, 3)
        rays_d = safe_normalize(rays_d)

        timeslice = nerf_camera.timestamp // 1

        vertices_ndc = torch.matmul(F.pad(vertices, pad=(0, 1), mode='constant', value=1.0), mvp).float().unsqueeze(0)
        rast, _ = dr.rasterize(self.glctx, vertices_ndc, self.faces, (h, w))
        # pix_face_idx = rast[0, :, :, -1] - 1  # [H, W]
        # pix_face_idx = pix_face_idx.view(-1, 1)
        # face_coords = self.verts_to_face_coords(self.temp_verts)

        # xyzs, _ = dr.interpolate(self.temp_verts.unsqueeze(0), rast, self.faces)  # [1, H, W, 3]
        xyzs, _ = dr.interpolate(vertices.unsqueeze(0), rast, self.faces)  # [1, H, W, 3]

        mask, _ = dr.interpolate(torch.ones_like(vertices[:, :1]).unsqueeze(0), rast, self.faces)  # [1, H, W, 1]
        mask_flatten = (mask > 0).view(-1).detach()
        xyzs = xyzs.view(-1, 3)

        rgbs = torch.zeros(h * w, 3, device=self._device, dtype=torch.float32)
        specular = torch.zeros(h * w, 3, device=self._device, dtype=torch.float32)

        if mask_flatten.any():
            timestamp = (nerf_camera.timestamp - self.time_duration[0]) / (self.time_duration[1] - self.time_duration[0])
            quantize_timestamp = math.floor(timestamp / 0.1) * 0.1
            masked_rgbs, masked_specular = self.color_field(xyzs[mask_flatten], rays_d[mask_flatten], quantize_timestamp, shading=shading)
            # with torch.cuda.amp.autocast(enabled=True):
            #     # masked_rgbs, masked_specular = self.color_field(xyzs[mask_flatten], rays_d[mask_flatten], timeslice, shading=shading)
            #     masked_rgbs, masked_specular = self.color_field(xyzs[mask_flatten], rays_d[mask_flatten], shading=shading)

            rgbs[mask_flatten] = masked_rgbs.float()
            if masked_specular is not None:
                specular[mask_flatten] = masked_specular.float()

        rgbs = rgbs.view(1, h, w, 3)
        alphas = mask.float()

        alphas = dr.antialias(alphas, rast, vertices_ndc, self.faces, pos_gradient_boost=1).squeeze(0).clamp(0, 1)
        rgbs = dr.antialias(rgbs, rast, vertices_ndc, self.faces, pos_gradient_boost=1).squeeze(0).clamp(0, 1)
        # alphas = alphas.squeeze(0)
        # rgbs = rgbs.squeeze(0)

        image = alphas * rgbs

        depth = alphas * rast[0, :, :, [2]]
        # obtain depth for vis
        depth = depth.permute(2, 0, 1)
        if mask_flatten.any():
            depth = depth * 2. - 1.
            depth = (2 * 0.01 * 100) / (100 + 0.01 - depth * (100 - 0.01))
            depth_filter = depth >= 1.
            if depth_filter.any():
                d_min = depth[depth_filter].min()
            else:
                d_min = depth.min()
            d_max = depth.max()
            depth = (depth - d_min) / (d_max - d_min)

        T = 1 - alphas

        # trig_id for updating trig errors
        trig_id = rast[0, :, :, -1] - 1  # [h, w]
        self.triangles_errors_id = trig_id

        if bg_color is None:
            bg_color = 0

        image = image + T * bg_color

        image = image.view(h, w, 3).permute(2, 0, 1)
        depth = depth.view(h, w, 1).permute(2, 0, 1)

        # mesh = Meshes(verts=[vertices], faces=[self.faces])
        results = {'depth': depth, 'image': image, 'alpha': (1 - T).permute(2, 0, 1), 'mesh': None, 'specular': specular}
        return results

    def render_image_nvdiffrast_pred_position(self, nerf_camera, p3d_camera, bg_color=None, pred_position=False, shading='full'):
        if pred_position and self.binded_to_surface_mesh:
            pos_delta = self.pos_pred(self.vertices)
            vertices = self._points + pos_delta
            self.deformated_position = pos_delta
        else:
            vertices = self._points

        mvp = nerf_camera.full_proj_transform
        h, w = nerf_camera.image_height, nerf_camera.image_width

        if nerf_camera.ray_d is None:
            _, ray_d = nerf_camera.compute_rays()
        else:
            ray_d = nerf_camera.ray_d
        rays_d = ray_d.contiguous().view(w * h, 3)
        rays_d = safe_normalize(rays_d)

        timeslice = nerf_camera.timestamp // 1

        vertices_ndc = torch.matmul(F.pad(vertices, pad=(0, 1), mode='constant', value=1.0), mvp).float().unsqueeze(0)
        rast, _ = dr.rasterize(self.glctx, vertices_ndc, self.faces, (h, w))
        # pix_face_idx = rast[0, :, :, -1] - 1  # [H, W]
        # pix_face_idx = pix_face_idx.view(-1, 1)
        # face_coords = self.verts_to_face_coords(self.temp_verts)

        # xyzs, _ = dr.interpolate(self.temp_verts.unsqueeze(0), rast, self.faces)  # [1, H, W, 3]
        xyzs, _ = dr.interpolate(vertices.unsqueeze(0), rast, self.faces)  # [1, H, W, 3]

        mask, _ = dr.interpolate(torch.ones_like(vertices[:, :1]).unsqueeze(0), rast, self.faces)  # [1, H, W, 1]
        mask_flatten = (mask > 0).view(-1).detach()
        xyzs = xyzs.view(-1, 3)

        rgbs = torch.zeros(h * w, 3, device=self._device, dtype=torch.float32)
        specular = torch.zeros(h * w, 3, device=self._device, dtype=torch.float32)

        if mask_flatten.any():
            timestamp = (nerf_camera.timestamp - self.time_duration[0]) / (self.time_duration[1] - self.time_duration[0])
            quantize_timestamp = math.floor(timestamp / 0.1) * 0.1
            masked_rgbs, masked_specular = self.color_field(xyzs[mask_flatten], rays_d[mask_flatten], quantize_timestamp, shading=shading)
            # with torch.cuda.amp.autocast(enabled=True):
            #     # masked_rgbs, masked_specular = self.color_field(xyzs[mask_flatten], rays_d[mask_flatten], timeslice, shading=shading)
            #     masked_rgbs, masked_specular = self.color_field(xyzs[mask_flatten], rays_d[mask_flatten], shading=shading)

            rgbs[mask_flatten] = masked_rgbs.float()
            if masked_specular is not None:
                specular[mask_flatten] = masked_specular.float()

        rgbs = rgbs.view(1, h, w, 3)
        alphas = mask.float()

        alphas = dr.antialias(alphas, rast, vertices_ndc, self.faces, pos_gradient_boost=1).squeeze(0).clamp(0, 1)
        rgbs = dr.antialias(rgbs, rast, vertices_ndc, self.faces, pos_gradient_boost=1).squeeze(0).clamp(0, 1)
        # alphas = alphas.squeeze(0)
        # rgbs = rgbs.squeeze(0)

        image = alphas * rgbs

        depth = alphas * rast[0, :, :, [2]]
        # obtain depth for vis
        depth = depth.permute(2, 0, 1)
        if mask_flatten.any():
            depth = depth * 2. - 1.
            depth = (2 * 0.01 * 100) / (100 + 0.01 - depth * (100 - 0.01))
            depth_filter = depth >= 1.
            if depth_filter.any():
                d_min = depth[depth_filter].min()
            else:
                d_min = depth.min()
            d_max = depth.max()
            depth = (depth - d_min) / (d_max - d_min)

        T = 1 - alphas

        # trig_id for updating trig errors
        trig_id = rast[0, :, :, -1] - 1  # [h, w]
        self.triangles_errors_id = trig_id

        if bg_color is None:
            bg_color = 0

        image = image + T * bg_color

        image = image.view(h, w, 3).permute(2, 0, 1)
        depth = depth.view(h, w, 1).permute(2, 0, 1)

        # mesh = Meshes(verts=[vertices], faces=[self.faces])
        results = {'depth': depth, 'image': image, 'alpha': (1 - T).permute(2, 0, 1), 'mesh': None, 'specular': specular}
        return results

    def refine_texture_nvidiffrast(self, nerf_camera, p3d_camera, verts, faces, vert_uvs, face_vus, texture_map):
        vertices = verts

        mvp = nerf_camera.full_proj_transform
        h, w = nerf_camera.image_height, nerf_camera.image_width

        rays_d = nerf_camera.ray_d.contiguous().view(w * h, 3)
        rays_d = safe_normalize(rays_d)

        vertices_ndc = torch.matmul(F.pad(vertices, pad=(0, 1), mode='constant', value=1.0), mvp).float().unsqueeze(0)
        rast, _ = dr.rasterize(self.glctx, vertices_ndc, faces, (h, w))

        texc, _ = dr.interpolate(vert_uvs[None, ...], rast, face_vus)
        # color = dr.texture(texture_map[None, ...], texc, filter_mode='linear')
        color = dr.texture(self._texutre[None, ...], texc, filter_mode='linear')
        o_color = color.view(h, w, 3).permute(2, 0, 1)

        texnet = False
        if texnet:
            mask, _ = dr.interpolate(torch.ones_like(vertices[:, :1]).unsqueeze(0), rast, faces)  # [1, H, W, 1]
            mask_flatten = (mask > 0).view(-1).detach()
            color = color.view(-1, 3)

            rgbs = torch.zeros(h * w, 3, device=self.device, dtype=torch.float32)

            if mask_flatten.any():
                with torch.cuda.amp.autocast(enabled=True):
                    masked_rgbs, _ = self.color_field(color[mask_flatten], rays_d[mask_flatten])

                rgbs[mask_flatten] = masked_rgbs.float()

            rgbs = rgbs.view(1, h, w, 3)
            alphas = mask.float()

            # alphas = dr.antialias(alphas, rast, vertices_ndc, faces, pos_gradient_boost=1).squeeze(0).clamp(0, 1)
            # rgbs = dr.antialias(rgbs, rast, vertices_ndc, faces, pos_gradient_boost=1).squeeze(0).clamp(0, 1)
            alphas = alphas.squeeze(0)
            rgbs = rgbs.squeeze(0)

            image = alphas * rgbs

            depth = alphas * rast[0, :, :, [2]]
            # obtain depth for vis
            depth = depth.permute(2, 0, 1)
            if mask_flatten.any():
                depth = depth * 2. - 1.
                depth = (2 * 0.01 * 100) / (100 + 0.01 - depth * (100 - 0.01))
                d_min = depth[depth >= 1.].min()
                d_max = depth.max()
                depth = (depth - d_min) / (d_max - d_min)

            T = 1 - alphas

            # trig_id for updating trig errors
            trig_id = rast[0, :, :, -1] - 1  # [h, w]
            self.triangles_errors_id = trig_id

            bg_color = 0
            image = image + T * bg_color
        else:
            image = color.clamp(0, 1)
            depth = rast[0, :, :, [2]]
            depth = depth.permute(2, 0, 1)
            depth = depth * 2. - 1.
            depth = (2 * 0.01 * 100) / (100 + 0.01 - depth * (100 - 0.01))
            d_min = depth[depth >= 1.].min()
            d_max = depth.max()
            depth = (depth - d_min) / (d_max - d_min)

        image = image.view(h, w, 3).permute(2, 0, 1)
        depth = depth.view(h, w)

        results = {'depth': depth, 'image': image, 'alpha': o_color, 'mesh': None}
        return results

    def render_static_image_from_obj(self, nerf_camera, verts, faces, vert_uvs, face_uvs, texture_maps, shading='full'):
        mvp = nerf_camera.full_proj_transform
        h, w = nerf_camera.image_height, nerf_camera.image_width

        # render static by nvdiffrast
        vertices_ndc = torch.matmul(F.pad(verts, pad=(0, 1), mode='constant', value=1.0), mvp).float().unsqueeze(0)
        rast, _ = dr.rasterize(self.glctx, vertices_ndc, faces, (h, w))

        texc, _ = dr.interpolate(vert_uvs[None, ...], rast, face_uvs)

        albedo_tex = texture_maps[0]
        albedo = dr.texture(albedo_tex[None, ...], texc, filter_mode='linear')
        # albedo = albedo.clamp(0, 1)
        albedo = albedo.view(h, w, 3).permute(2, 0, 1)

        if shading == 'albedo':
            return albedo

        if nerf_camera.ray_d is None:
            _, ray_d = nerf_camera.compute_rays()
        else:
            ray_d = nerf_camera.ray_d
        rays_d = ray_d.contiguous() # .view(w * h, 3)
        rays_d = safe_normalize(rays_d)

        specular_1_lobe_tex = texture_maps[1]
        specular_1_lobe = dr.texture(specular_1_lobe_tex[None, ...], texc, filter_mode='linear')
        specular_1_mu_tex = texture_maps[2]
        specular_1_mu = dr.texture(specular_1_mu_tex[None, ...], texc, filter_mode='linear')
        specular_2_lobe_tex = texture_maps[3]
        specular_2_lobe = dr.texture(specular_2_lobe_tex[None, ...], texc, filter_mode='linear')
        specular_2_mu_tex = texture_maps[4]
        specular_2_mu = dr.texture(specular_2_mu_tex[None, ...], texc, filter_mode='linear')

        specular_1 = specular_1_mu[0, ...] * torch.exp((rays_d * specular_1_lobe[0, ...] - 1) / 0.1)
        specular_2 = specular_2_mu[0, ...] * torch.exp((rays_d * specular_2_lobe[0, ...] - 1) / 0.1)
        specular = specular_1 + specular_2
        # specular = specular.clamp(0, 1)
        specular = specular.view(h, w, 3).permute(2, 0, 1)

        if shading == 'specular':
            return specular
        else:
            return albedo + specular

    @torch.no_grad()
    def update_triangles_errors(self, loss):
        # loss: [H, W], detached!

        # always call after render, so self.triangles_errors_id is not None.
        indices = self.triangles_errors_id.view(-1).long()
        mask = (indices >= 0)

        indices = indices[mask].contiguous()
        values = loss.view(-1)[mask].contiguous()

        global TORCH_SCATTER

        if TORCH_SCATTER is None:
            import torch_scatter
            TORCH_SCATTER = torch_scatter

        TORCH_SCATTER.scatter_add(values, indices, out=self.triangles_errors)
        TORCH_SCATTER.scatter_add(torch.ones_like(values), indices, out=self.triangles_errors_cnt)

        self.triangles_errors_id = None

    @torch.no_grad()
    def refine_and_decimate(self, console):
        v = (self.vertices + self.vertices_offsets).detach().cpu().numpy()
        # v = self.vertices.detach().cpu().numpy()
        f = self.faces.detach().cpu().numpy()
        # c = self.feature_dc.detach().cpu().numpy()

        errors = self.triangles_errors.cpu().numpy()

        cnt = self.triangles_errors_cnt.cpu().numpy()
        cnt_mask = cnt > 0
        errors[cnt_mask] = errors[cnt_mask] / cnt[cnt_mask]

        # only care about the inner mesh
        errors = errors[:self.f_cumsum[1]]
        cnt_mask = cnt_mask[:self.f_cumsum[1]]

        # find a threshold to decide whether we perform subdivision / decimation.
        thresh_refine = np.percentile(errors[cnt_mask], 90)
        thresh_decimate = np.percentile(errors[cnt_mask], 50)

        mask = np.zeros_like(errors)
        mask[(errors > thresh_refine) & cnt_mask] = 1
        mask[(errors < thresh_decimate) & cnt_mask] = 0.5

        console.print(f'[INFO] faces to decimate {(mask == 0.5).sum()}, faces to refine {(mask == 1).sum()}')

        _ori_vert_shape = v.shape
        _ori_face_shape = f.shape
        v, f = decimate_and_refine_mesh(v, f, mask, decimate_ratio=0.1, refine_size=0.01, refine_remesh_size=0, console=console)
        console.print(f'[INFO] mesh decimating & subdividing: {_ori_vert_shape} --> {v.shape}, {_ori_face_shape} --> {f.shape}')

        # export
        mesh = trimesh.Trimesh(v, f, process=False)
        v, f = mesh.vertices, mesh.faces

        # fix counters
        self.v_cumsum[1:] += v.shape[0] - self.v_cumsum[1]
        self.f_cumsum[1:] += f.shape[0] - self.f_cumsum[1]

        points = torch.from_numpy(v).float().contiguous().to(self._device)  # [N, 3]
        self.temp_verts = points
        self._points = nn.Parameter(points, requires_grad=False).to(self._device)

        surface_mesh_faces = torch.from_numpy(f).int().contiguous().to(self._device)
        self._surface_mesh_faces = nn.Parameter(surface_mesh_faces, requires_grad=False).to(self._device)

        # re-init
        self.vertices_offsets = nn.Parameter(torch.zeros_like(self.vertices), requires_grad=True).to(self._device)

        self.triangles_errors = torch.zeros_like(self._surface_mesh_faces[:, 0], dtype=torch.float32)
        self.triangles_errors_cnt = torch.zeros_like(self._surface_mesh_faces[:, 0], dtype=torch.float32)

        return mesh

    def compute_level_surface_points_from_camera_fast(
            self,
            nerf_camera,
            p3d_camera,
            cam_idx=0,
            rasterizer=None,
            surface_levels=[0.1, 0.3, 0.5],  # 0.5 or 0.1
            n_surface_points=-1,
            primitive_types=None,  # Should be 'diamond'
            triangle_scale=None,  # Should be 2.
            splat_mesh=True,  # True
            n_points_in_range=21,  # 21
            range_size=3.,  # 3.
            n_points_per_pass=2_000_000,
            density_factor=1.,
            return_pixel_idx=False,
            return_gaussian_idx=False,
            return_normals=False,
            compute_flat_normals=False,
            compute_intersection_for_flat_gaussian=False,  # Should be False
            use_gaussian_depth=False,  # False until now. TODO: Test with True
            just_use_depth_as_level=False,  # Should be False
    ):
        # Remember to reset neighbors and update texture features before calling this function
        assert nerf_camera is not None

        if primitive_types is not None:
            self.primitive_types = primitive_types

        if triangle_scale is not None:
            self.triangle_scale = triangle_scale

        if rasterizer is None:
            faces_per_pixel = 10
            max_faces_per_bin = 50_000

            mesh_raster_settings = RasterizationSettings(
                image_size=(self.image_height, self.image_width),
                blur_radius=0.0,
                faces_per_pixel=faces_per_pixel,
                max_faces_per_bin=max_faces_per_bin
            )
            rasterizer = MeshRasterizer(
                cameras=nerf_camera,
                raster_settings=mesh_raster_settings,
            )

        # Compute splatted depth
        # (either using Gaussian Splatting rasterizer,
        # or using PyTorch3D's triangle rasterizer for sharper results
        # and instant access to closest gaussian index for each pixel.)
        if use_gaussian_depth:
            outputs = self.render_image_gaussian_rasterizer(
                nerf_camera=nerf_camera,
                p3d_camera=p3d_camera,
                verbose=False,
                bg_color_channel=None,
                sh_deg=3,  # useless
                sh_rotations=None,
                compute_color_in_rasterizer=True,
                compute_covariance_in_rasterizer=True,
                return_2d_radii=True
            )
            depth = outputs['depth'].transpose[0, 1].transpose[1, 2].contiguous()[..., 0]
        else:
            # textures_img = self.get_texture_img(
            #     p3d_cameras[cam_idx]
            # )

            if splat_mesh:
                mesh = self.splat_mesh(p3d_camera)
            else:
                mesh = self.mesh

            # mesh.textures._maps_padded = textures_img[None]

            fragments = rasterizer(mesh, cameras=p3d_camera)
            depth = fragments.zbuf[0, ..., 0]
        no_depth_mask = depth < 0.
        depth[no_depth_mask] = depth.max() * 1.05

        # We backproject the points in world space
        batch_size = 1
        x_tab = torch.Tensor([[i for j in range(self.image_width)] for i in range(self.image_height)]).to(self.device)
        y_tab = torch.Tensor([[j for j in range(self.image_width)] for i in range(self.image_height)]).to(self.device)
        ndc_x_tab = self.image_width / min(self.image_width,
                                           self.image_height) - (y_tab / (min(self.image_width,
                                                                              self.image_height) - 1)) * 2
        ndc_y_tab = self.image_height / min(self.image_width,
                                            self.image_height) - (x_tab / (min(self.image_width,
                                                                               self.image_height) - 1)) * 2

        ndc_points = torch.cat((ndc_x_tab.view(1, -1, 1).expand(batch_size, -1, -1),
                                ndc_y_tab.view(1, -1, 1).expand(batch_size, -1, -1),
                                depth.view(batch_size, -1, 1)),
                               dim=-1
                               ).view(batch_size, self.image_height * self.image_width, 3)

        fov_cameras = p3d_camera
        no_proj_mask = no_depth_mask.view(-1)
        ndc_points = ndc_points[0][~no_proj_mask][None]  # Remove pixels with no projection
        if n_surface_points == -1:
            n_surface_points = ndc_points.shape[1]
            ndc_points_idx = torch.arange(n_surface_points)
        else:
            n_surface_points = min(n_surface_points, ndc_points.shape[1])
            ndc_points_idx = torch.randperm(ndc_points.shape[1])[:n_surface_points]
            ndc_points = ndc_points[:, ndc_points_idx]
        all_world_points = fov_cameras.unproject_points(ndc_points, scaled_depth_input=False).view(-1, 3)

        # Gather info about gaussians surrounding each 3D point
        if use_gaussian_depth:
            closest_gaussians_idx = self.get_gaussians_closest_to_samples(all_world_points)
            gaussian_idx = closest_gaussians_idx[..., 0]
        else:
            gaussian_idx = fragments.pix_to_face[..., 0].view(-1) // self.n_triangles_per_gaussian
            gaussian_idx = gaussian_idx[~no_proj_mask][ndc_points_idx]
            closest_gaussians_idx = self.knn_idx[gaussian_idx]

        # We compute the standard deviation of the gaussian at each point
        gaussian_to_camera = torch.nn.functional.normalize(fov_cameras.get_camera_center() - self.points, dim=-1)
        gaussian_standard_deviations = (self.scaling * quaternion_apply(quaternion_invert(self.quaternions), gaussian_to_camera)).norm(
            dim=-1)
        points_stds = gaussian_standard_deviations[closest_gaussians_idx[..., 0]]

        # We compute ray samples
        points_range = torch.linspace(-range_size, range_size, n_points_in_range).to(self.device).view(1, -1,
                                                                                                       1)  # (1, n_points_in_range, 1)
        points_range = points_range * points_stds[..., None, None].expand(-1, n_points_in_range, 1)  # (n_points, n_points_in_range, 1)
        camera_to_samples = torch.nn.functional.normalize(all_world_points - fov_cameras.get_camera_center(), dim=-1)  # (n_points, 3)
        samples = (all_world_points[:, None, :] + points_range * camera_to_samples[:, None, :]).view(-1,
                                                                                                     3)  # (n_points * n_points_in_range, 3)
        samples_closest_gaussians_idx = closest_gaussians_idx[:, None, :].expand(-1, n_points_in_range, -1).reshape(-1, self.knn_to_track)

        # Compute densities of all samples
        densities = torch.zeros(len(samples), dtype=torch.float, device=self.device)
        gaussian_strengths = self.strengths
        gaussian_centers = self.points
        gaussian_inv_scaled_rotation = self.get_covariance(return_full_matrix=True, return_sqrt=True, inverse_scales=True)

        for i in range(0, len(samples), n_points_per_pass):
            i_start = i
            i_end = min(len(samples), i + n_points_per_pass)

            pass_closest_gaussians_idx = samples_closest_gaussians_idx[i_start:i_end]

            closest_gaussian_centers = gaussian_centers[pass_closest_gaussians_idx]
            closest_gaussian_inv_scaled_rotation = gaussian_inv_scaled_rotation[pass_closest_gaussians_idx]
            closest_gaussian_strengths = gaussian_strengths[pass_closest_gaussians_idx]

            shift = (samples[i_start:i_end, None] - closest_gaussian_centers)
            if not compute_intersection_for_flat_gaussian:
                warped_shift = closest_gaussian_inv_scaled_rotation.transpose(-1, -2) @ shift[..., None]
                neighbor_opacities = (warped_shift[..., 0] * warped_shift[..., 0]).sum(dim=-1).clamp(min=0., max=1e8)
            else:
                closest_gaussian_normals = self.get_normals()[pass_closest_gaussians_idx]
                closest_gaussian_min_scales = self.scaling.min(dim=-1)[0][pass_closest_gaussians_idx]
                neighbor_opacities = (shift * closest_gaussian_normals).sum(dim=-1).pow(2) / (closest_gaussian_min_scales).pow(2)
            neighbor_opacities = density_factor * closest_gaussian_strengths[..., 0] * torch.exp(-1. / 2 * neighbor_opacities)
            pass_densities = neighbor_opacities.sum(dim=-1)
            pass_density_mask = pass_densities >= 1.
            pass_densities[pass_density_mask] = pass_densities[pass_density_mask] / (pass_densities[pass_density_mask].detach() + 1e-12)

            densities[i_start:i_end] = pass_densities
        densities = densities.reshape(-1, n_points_in_range)

        # Compute first surface intersection points
        all_outputs = {}
        for surface_level in surface_levels:
            outputs = {}

            under_level = (densities - surface_level < 0)
            above_level = (densities - surface_level > 0)

            _, first_point_above_level = above_level.max(dim=-1, keepdim=True)
            empty_pixels = ~under_level[..., 0] + (first_point_above_level[..., 0] == 0)

            if not just_use_depth_as_level:
                valid_densities = densities[~empty_pixels]
                valid_range = points_range[~empty_pixels][..., 0]
                valid_first_point_above_level = first_point_above_level[~empty_pixels]

                first_value_above_level = valid_densities.gather(dim=-1, index=valid_first_point_above_level).view(-1)
                value_before_level = valid_densities.gather(dim=-1, index=valid_first_point_above_level - 1).view(-1)

                first_t_above_level = valid_range.gather(dim=-1, index=valid_first_point_above_level).view(-1)
                t_before_level = valid_range.gather(dim=-1, index=valid_first_point_above_level - 1).view(-1)

                intersection_t = (surface_level - value_before_level) / (first_value_above_level - value_before_level) * (
                            first_t_above_level - t_before_level) + t_before_level
                intersection_points = (all_world_points[~empty_pixels] + intersection_t[:, None] * camera_to_samples[~empty_pixels])
            else:
                empty_pixels = torch.zeros_like(empty_pixels, dtype=torch.bool)
                intersection_points = all_world_points[~empty_pixels]
            outputs['intersection_points'] = intersection_points

            if return_pixel_idx:
                pixel_idx = torch.arange(self.image_height * self.image_width, dtype=torch.long, device=self.device)
                pixel_idx = pixel_idx[~no_proj_mask][ndc_points_idx][~empty_pixels]
                outputs['pixel_idx'] = pixel_idx

            if return_gaussian_idx:
                outputs['gaussian_idx'] = gaussian_idx[~empty_pixels]

            if return_normals:
                points_closest_gaussians_idx = closest_gaussians_idx[~empty_pixels]

                closest_gaussian_centers = gaussian_centers[points_closest_gaussians_idx]
                closest_gaussian_inv_scaled_rotation = gaussian_inv_scaled_rotation[points_closest_gaussians_idx]
                closest_gaussian_strengths = gaussian_strengths[points_closest_gaussians_idx]

                shift = (intersection_points[:, None] - closest_gaussian_centers)
                if not compute_intersection_for_flat_gaussian:
                    warped_shift = closest_gaussian_inv_scaled_rotation.transpose(-1, -2) @ shift[..., None]
                    neighbor_opacities = (warped_shift[..., 0] * warped_shift[..., 0]).sum(dim=-1).clamp(min=0., max=1e8)
                else:
                    closest_gaussian_normals = self.get_normals()[points_closest_gaussians_idx]
                    closest_gaussian_min_scales = self.scaling.min(dim=-1)[0][points_closest_gaussians_idx]
                    neighbor_opacities = (shift * closest_gaussian_normals).sum(dim=-1).pow(2) / (closest_gaussian_min_scales).pow(2)
                neighbor_opacities = density_factor * closest_gaussian_strengths[..., 0] * torch.exp(-1. / 2 * neighbor_opacities)

                if not compute_flat_normals:
                    density_grad = (neighbor_opacities[..., None] * (closest_gaussian_inv_scaled_rotation @ warped_shift)[..., 0]).sum(
                        dim=-2)
                else:
                    closest_gaussian_normals = self.get_normals()[points_closest_gaussians_idx]
                    closest_gaussian_min_scales = self.scaling.min(dim=-1, keepdim=True)[0][points_closest_gaussians_idx]
                    density_grad = (
                            neighbor_opacities[..., None] *
                            1. / (closest_gaussian_min_scales).pow(2) * (shift * closest_gaussian_normals).sum(dim=-1,
                                                                                                               keepdim=True) * closest_gaussian_normals
                    ).sum(dim=-2)

                intersection_normals = -torch.nn.functional.normalize(density_grad, dim=-1)
                outputs['normals'] = intersection_normals

            all_outputs[surface_level] = outputs

        return all_outputs

    def export_textured_mesh(self, path, texture_size=1024, console=None):
        import xatlas
        from sklearn.neighbors import NearestNeighbors
        from scipy.ndimage import binary_dilation, binary_erosion

        with torch.no_grad():
            pos_delta = self.pos_pred(self.vertices)
        vert = (self._points + pos_delta).detach()
        face = self.faces.detach()

        v_np = vert.cpu().numpy()  # [N, 3]
        f_np = face.cpu().numpy()  # [M, 3]

        h, w = texture_size, texture_size

        # unwrap uv in contracted space
        console.print('[INFO] construct uv coordinate')
        atlas = xatlas.Atlas()
        atlas.add_mesh(v_np, f_np)
        chart_options = xatlas.ChartOptions()
        chart_options.max_iterations = 0  # disable merge_chart for faster unwrap...
        pack_options = xatlas.PackOptions()
        atlas.generate(chart_options=chart_options, pack_options=pack_options)
        vmapping, ft_np, vt_np = atlas[0]  # [N], [M, 3], [N, 2]

        # saving obj and mtl files
        console.print('[INFO] Saving obj and mtl files')
        obj_file = os.path.join(path, f'mesh.obj')
        mtl_file = os.path.join(path, f'mesh.mtl')

        print(f'[INFO] writing obj mesh to {obj_file}')
        with open(obj_file, "w") as fp:

            fp.write(f'mtllib mesh.mtl \n')

            print(f'[INFO] writing vertices {v_np.shape}')
            for v in v_np:
                fp.write(f'v {v[0]} {v[1]} {v[2]} \n')

            print(f'[INFO] writing vertices texture coords {vt_np.shape}')
            for v in vt_np:
                fp.write(f'vt {v[0]} {1 - v[1]} \n')

            print(f'[INFO] writing faces {f_np.shape}')
            fp.write(f'usemtl defaultMat \n')
            for i in range(len(f_np)):
                fp.write(f"f {f_np[i, 0] + 1}/{ft_np[i, 0] + 1} {f_np[i, 1] + 1}/{ft_np[i, 1] + 1} {f_np[i, 2] + 1}/{ft_np[i, 2] + 1} \n")

        with open(mtl_file, "w") as fp:
            fp.write(f'newmtl defaultMat \n')
            fp.write(f'Ka 1 1 1 \n')
            fp.write(f'Kd 1 1 1 \n')
            fp.write(f'Ks 0 0 0 \n')
            fp.write(f'Tr 1 \n')
            fp.write(f'illum 1 \n')
            fp.write(f'Ns 0 \n')
            fp.write(f'map_Kd albedo.jpg \n')

        # render uv maps
        console.print('[INFO] rasterizer uv map')

        vt = torch.from_numpy(vt_np.astype(np.float32)).float().to(self.device)
        ft = torch.from_numpy(ft_np.astype(np.int64)).int().to(self.device)

        uv = vt * 2.0 - 1.0  # uvs to range [-1, 1]
        uv = torch.cat((uv, torch.zeros_like(uv[..., :1]), torch.ones_like(uv[..., :1])), dim=-1)  # [N, 4]

        rast, _ = dr.rasterize(self.glctx, uv.unsqueeze(0), ft, (h, w))  # [1, h, w, 4]
        xyzs, _ = dr.interpolate(vert.unsqueeze(0), rast, face)  # [1, h, w, 3]
        _mask, _ = dr.interpolate(torch.ones_like(vert[:, :1]).unsqueeze(0), rast, face)  # [1, h, w, 1]

        # masked query
        xyzs = xyzs.view(-1, 3)
        _mask = (_mask > 0).view(-1)

        xyzs = xyzs[_mask]  # [M, 3]

        # NN search as a queer antialiasing
        console.print('[INFO] Antialiasing uv map')
        mask = _mask.view(h, w)
        mask = mask.detach().cpu().numpy()

        inpaint_region = binary_dilation(mask, iterations=32)  # pad width
        inpaint_region[mask] = 0

        search_region = mask.copy()
        not_search_region = binary_erosion(search_region, iterations=3)
        search_region[not_search_region] = 0

        search_coords = np.stack(np.nonzero(search_region), axis=-1)
        inpaint_coords = np.stack(np.nonzero(inpaint_region), axis=-1)

        knn = NearestNeighbors(n_neighbors=1, algorithm='kd_tree').fit(search_coords)
        _, indices = knn.kneighbors(inpaint_coords)

        # query from network
        for quantize_timestamp in np.arange(0, 1, 0.1):
            console.print(f'[INFO] render uv map in timestamp {quantize_timestamp}')
            albedo = torch.zeros(h * w, 3, device=self.device, dtype=torch.float32)
            specular = torch.zeros(h * w, 2, 6, device=self.device, dtype=torch.float32)

            with torch.no_grad():
                all_albedo = []
                all_specular = []
                head = 0
                batch = 640000
                while head < xyzs.shape[0]:
                    tail = min(head + batch, xyzs.shape[0])
                    batch_albedo, specular_feat = self.color_field(xyzs[head:tail], None, quantize_timestamp, shading='feat')
                    all_albedo.append(batch_albedo)
                    all_specular.append(specular_feat)
                    head += batch

                albedo[_mask] = torch.cat(all_albedo, dim=0)
                all_specular = torch.cat(all_specular, dim=0)
                all_specular[..., :3] = all_specular[..., :3] / (torch.norm(all_specular[..., :3], dim=-1, keepdim=True))
                specular[_mask] = all_specular

            albedo = albedo.view(h, w, -1)  # 3 channels

            # quantize [0.0, 1.0] to [0, 255]
            albedo = albedo.detach().cpu().numpy()
            albedo = (albedo * 255).astype(np.uint8)

            specular = specular.view(h, w, 2, 6)  #

            specular1 = specular[:, :, 0, :3]  # SGLobes
            specular1 = specular1.detach().cpu().numpy()
            specular1 = (specular1 + 1) / 2
            specular1 = (specular1 * 255).astype(np.uint8)

            specular2 = specular[:, :, 0, 3:6]  # SGMus
            specular2 = specular2.detach().cpu().numpy()
            specular2 = (specular2 * 255).astype(np.uint8)

            specular3 = specular[:, :, 1, :3]  # SGLobes
            specular3 = specular3.detach().cpu().numpy()
            specular3 = (specular3 + 1) / 2
            specular3 = (specular3 * 255).astype(np.uint8)

            specular4 = specular[:, :, 1, 3:6]  # SGMus
            specular4 = specular4.detach().cpu().numpy()
            specular4 = (specular4 * 255).astype(np.uint8)

            albedo[tuple(inpaint_coords.T)] = albedo[tuple(search_coords[indices[:, 0]].T)]

            specular1[tuple(inpaint_coords.T)] = specular1[tuple(search_coords[indices[:, 0]].T)]
            specular2[tuple(inpaint_coords.T)] = specular2[tuple(search_coords[indices[:, 0]].T)]
            specular3[tuple(inpaint_coords.T)] = specular3[tuple(search_coords[indices[:, 0]].T)]
            specular4[tuple(inpaint_coords.T)] = specular4[tuple(search_coords[indices[:, 0]].T)]

            # saving feature image
            console.print('[INFO] Saving texture image')  # [cv2.IMWRITE_JPEG_QUALITY, 95]， [cv2.IMWRITE_PNG_COMPRESSION, 3]
            idx = int(quantize_timestamp*10)
            albedo = cv2.cvtColor(albedo[..., :3], cv2.COLOR_RGB2BGR)  # albedo
            cv2.imwrite(os.path.join(path, f'albedo_{idx}.jpg'), albedo)

            specular1 = cv2.cvtColor(specular1[..., :3], cv2.COLOR_RGB2BGR)  # specular1
            cv2.imwrite(os.path.join(path, f'specular1_{idx}.jpg'), specular1)
            specular2 = cv2.cvtColor(specular2[..., :3], cv2.COLOR_RGB2BGR)  # specular2
            cv2.imwrite(os.path.join(path, f'specular2_{idx}.jpg'), specular2)
            specular3 = cv2.cvtColor(specular3[..., :3], cv2.COLOR_RGB2BGR)  # specular3
            cv2.imwrite(os.path.join(path, f'specular3_{idx}.jpg'), specular3)
            specular4 = cv2.cvtColor(specular4[..., :3], cv2.COLOR_RGB2BGR)  # specular4
            cv2.imwrite(os.path.join(path, f'specular4_{idx}.jpg'), specular4)

            torch.cuda.empty_cache()

    def export_one_textured_mesh(self, path, texture_size=1024, console=None):
        import xatlas
        from sklearn.neighbors import NearestNeighbors
        from scipy.ndimage import binary_dilation, binary_erosion

        with torch.no_grad():
            pos_delta = self.pos_pred(self.vertices)
        vert = (self._points + pos_delta).detach()
        face = self.faces.detach()

        v_np = vert.cpu().numpy()  # [N, 3]
        f_np = face.cpu().numpy()  # [M, 3]

        h, w = texture_size, texture_size

        # unwrap uv in contracted space
        console.print('[INFO] construct uv coordinate')
        atlas = xatlas.Atlas()
        atlas.add_mesh(v_np, f_np)
        chart_options = xatlas.ChartOptions()
        chart_options.max_iterations = 0  # disable merge_chart for faster unwrap...
        pack_options = xatlas.PackOptions()
        atlas.generate(chart_options=chart_options, pack_options=pack_options)
        vmapping, ft_np, vt_np = atlas[0]  # [N], [M, 3], [N, 2]

        # saving obj and mtl files
        console.print('[INFO] Saving obj and mtl files')
        obj_file = os.path.join(path, f'mesh.obj')
        mtl_file = os.path.join(path, f'mesh.mtl')

        print(f'[INFO] writing obj mesh to {obj_file}')
        with open(obj_file, "w") as fp:

            fp.write(f'mtllib mesh.mtl \n')

            print(f'[INFO] writing vertices {v_np.shape}')
            for v in v_np:
                fp.write(f'v {v[0]} {v[1]} {v[2]} \n')

            print(f'[INFO] writing vertices texture coords {vt_np.shape}')
            for v in vt_np:
                fp.write(f'vt {v[0]} {1 - v[1]} \n')

            print(f'[INFO] writing faces {f_np.shape}')
            fp.write(f'usemtl defaultMat \n')
            for i in range(len(f_np)):
                fp.write(f"f {f_np[i, 0] + 1}/{ft_np[i, 0] + 1} {f_np[i, 1] + 1}/{ft_np[i, 1] + 1} {f_np[i, 2] + 1}/{ft_np[i, 2] + 1} \n")

        with open(mtl_file, "w") as fp:
            fp.write(f'newmtl defaultMat \n')
            fp.write(f'Ka 1 1 1 \n')
            fp.write(f'Kd 1 1 1 \n')
            fp.write(f'Ks 0 0 0 \n')
            fp.write(f'Tr 1 \n')
            fp.write(f'illum 1 \n')
            fp.write(f'Ns 0 \n')
            fp.write(f'map_Kd color_0.jpg \n')

        # render uv maps
        console.print('[INFO] rasterizer uv map')

        vt = torch.from_numpy(vt_np.astype(np.float32)).float().to(self.device)
        ft = torch.from_numpy(ft_np.astype(np.int64)).int().to(self.device)

        uv = vt * 2.0 - 1.0  # uvs to range [-1, 1]
        uv = torch.cat((uv, torch.zeros_like(uv[..., :1]), torch.ones_like(uv[..., :1])), dim=-1)  # [N, 4]

        rast, _ = dr.rasterize(self.glctx, uv.unsqueeze(0), ft, (h, w))  # [1, h, w, 4]
        xyzs, _ = dr.interpolate(vert.unsqueeze(0), rast, face)  # [1, h, w, 3]
        _mask, _ = dr.interpolate(torch.ones_like(vert[:, :1]).unsqueeze(0), rast, face)  # [1, h, w, 1]

        # masked query
        xyzs = xyzs.view(-1, 3)
        _mask = (_mask > 0).view(-1)

        xyzs = xyzs[_mask]  # [M, 3]

        # NN search as a queer antialiasing
        console.print('[INFO] Antialiasing uv map')
        mask = _mask.view(h, w)
        mask = mask.detach().cpu().numpy()

        inpaint_region = binary_dilation(mask, iterations=32)  # pad width
        inpaint_region[mask] = 0

        search_region = mask.copy()
        not_search_region = binary_erosion(search_region, iterations=3)
        search_region[not_search_region] = 0

        search_coords = np.stack(np.nonzero(search_region), axis=-1)
        inpaint_coords = np.stack(np.nonzero(inpaint_region), axis=-1)

        knn = NearestNeighbors(n_neighbors=1, algorithm='kd_tree').fit(search_coords)
        _, indices = knn.kneighbors(inpaint_coords)

        # query from network
        for quantize_timestamp in np.arange(0, 1, 0.1):
            console.print(f'[INFO] render uv map in timestamp {quantize_timestamp}')
            albedo = torch.zeros(h * w, 3, device=self.device, dtype=torch.float32)
            specular = torch.zeros(h * w, 2, 6, device=self.device, dtype=torch.float32)

            with torch.no_grad():
                all_albedo = []
                head = 0
                batch = 640000
                while head < xyzs.shape[0]:
                    tail = min(head + batch, xyzs.shape[0])
                    batch_albedo, _ = self.color_field(xyzs[head:tail], None, quantize_timestamp, shading='albedo')
                    batch_albedo = batch_albedo.clamp(0, 1)
                    all_albedo.append(batch_albedo)
                    head += batch

                albedo[_mask] = torch.cat(all_albedo, dim=0)

            albedo = albedo.view(h, w, -1)  # 3 channels

            # quantize [0.0, 1.0] to [0, 255]
            albedo = albedo.detach().cpu().numpy()
            albedo = (albedo * 255).astype(np.uint8)

            albedo[tuple(inpaint_coords.T)] = albedo[tuple(search_coords[indices[:, 0]].T)]

            # saving feature image
            console.print('[INFO] Saving texture image')  # [cv2.IMWRITE_JPEG_QUALITY, 95]， [cv2.IMWRITE_PNG_COMPRESSION, 3]
            idx = int(quantize_timestamp*10)
            albedo = cv2.cvtColor(albedo[..., :3], cv2.COLOR_RGB2BGR)  # albedo
            cv2.imwrite(os.path.join(path, f'color_{idx}.jpg'), albedo)
            cv2.imwrite(os.path.join(path, f'color_{idx}.png'), albedo, [cv2.IMWRITE_PNG_COMPRESSION, 0])
            # cv2.imwrite(os.path.join(path, f'color3_{idx}.png'), albedo, [cv2.IMWRITE_PNG_COMPRESSION, 3])

            torch.cuda.empty_cache()


    def save_texture_only(self, path):
        # quantize [0.0, 1.0] to [0, 255]
        feats = self._texutre.detach().cpu().numpy()
        feats = (feats * 255).astype(np.uint8)

        # saving feature image
        feats0 = cv2.cvtColor(feats[..., :3], cv2.COLOR_RGB2BGR)  # albedo
        cv2.imwrite(path, feats0)

    def save_model(self, path, **kwargs):
        checkpoint = {}
        checkpoint['state_dict'] = self.state_dict()
        for k, v in kwargs.items():
            checkpoint[k] = v
        torch.save(checkpoint, path)

    def obtain_model_params(self):
        return self.state_dict()

    def save_mesh(self, path):
        v = self.vertices.detach().cpu().numpy()
        f = self.faces.detach().cpu().numpy()
        mesh = trimesh.Trimesh(v, f, process=False)
        mesh.export(path)


def _convert_vertex_colors_to_texture(
        rc: SuGaR,
        colors: torch.Tensor,
        square_size: int = 4,
):
    points_to_mesh = rc.points

    n_square_per_axis = int(np.sqrt(len(points_to_mesh)) + 1)
    texture_size = square_size * n_square_per_axis

    n_features = colors.shape[-1]

    point_idx_per_pixel = torch.zeros(texture_size, texture_size, device=rc.device).int()

    with torch.no_grad():
        # Build face UVs
        faces_uv = torch.Tensor(
            [[0, 2, 1], [0, 3, 2]]
        ).to(rc.device)[None] + 4 * torch.arange(len(points_to_mesh), device=rc.device)[:, None, None]
        faces_uv = faces_uv.view(-1, 3).long()

        # Build verts UVs
        verts_coords = torch.cartesian_prod(
            torch.arange(n_square_per_axis, device=rc.device),
            torch.arange(n_square_per_axis, device=rc.device)
        )[:, None] * square_size
        verts_uv = torch.Tensor(
            [[1., 1.], [1., square_size - 1], [square_size - 1, square_size - 1], [square_size - 1, 1.]]
        ).to(rc.device)[None] + verts_coords
        verts_uv = verts_uv.view(-1, 2).long()[:4 * len(points_to_mesh)] / texture_size

        # Build texture image
        texture_img = torch.zeros(texture_size, texture_size, n_features, device=rc.device)
        n_squares_filled = 0
        for i in range(n_square_per_axis):
            for j in range(n_square_per_axis):
                if n_squares_filled >= len(points_to_mesh):
                    break
                start_idx_i = i * square_size
                start_idx_j = j * square_size
                texture_img[...,
                start_idx_i:start_idx_i + square_size,
                start_idx_j:start_idx_j + square_size, :] = colors[i * n_square_per_axis + j].unsqueeze(0).unsqueeze(0)
                point_idx_per_pixel[...,
                start_idx_i:start_idx_i + square_size,
                start_idx_j:start_idx_j + square_size] = i * n_square_per_axis + j
                n_squares_filled += 1

        texture_img = texture_img.transpose(0, 1)
        texture_img = texture_img.flip(0)

        point_idx_per_pixel = point_idx_per_pixel.transpose(0, 1)
        point_idx_per_pixel = point_idx_per_pixel.flip(0)

    return faces_uv, verts_uv, texture_img, point_idx_per_pixel
