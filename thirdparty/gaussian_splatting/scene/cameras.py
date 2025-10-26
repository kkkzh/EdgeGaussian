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
import copy

import torch
from torch import nn
import numpy as np
from utils.graphics_utils import getWorld2View2, getProjectionMatrix, getProjectionMatrixCV, getProjectionMatrixCenterShift
from utils.graphics_utils import fov2focal

# def fov2focal(fov, pixels):
#     return pixels / (2 * math.tan(fov / 2))
from kornia import create_meshgrid
from helper_model import pix2ndc
from copy import deepcopy


class Camera(nn.Module):
    def __init__(
        self,
        colmap_id,
        R,
        T,
        FoVx,
        FoVy,
        image,
        gt_alpha_mask,
        image_name,
        uid,
        trans=np.array([0.0, 0.0, 0.0]),
        scale=1.0,
        data_device="cuda",
        near=0.01,
        far=100.0,
        timestamp=0.0,
        rayo=None,
        rayd=None,
        rays=None,
        cxr=0.0,
        cyr=0.0,
    ):
        super(Camera, self).__init__()

        self.uid = uid
        self.colmap_id = colmap_id
        self.R = R
        self.T = T
        self.FoVx = FoVx
        self.FoVy = FoVy
        self.image_name = image_name
        self.timestamp = timestamp

        try:
            self.data_device = torch.device(data_device)
        except Exception as e:
            print(e)
            print(f"[Warning] Custom device {data_device} failed, fallback to default cuda device")
            self.data_device = torch.device("cuda")

        # image is real image
        if not isinstance(image, tuple):
            if "camera_" not in image_name:
                self.original_image = image.clamp(0.0, 1.0).to(self.data_device)
            else:
                self.original_image = image.clamp(0.0, 1.0).half().to(self.data_device)
            self.image_width = self.original_image.shape[2]
            self.image_height = self.original_image.shape[1]
            if gt_alpha_mask is not None:
                self.original_image *= gt_alpha_mask.to(self.data_device)
            else:
                self.original_image *= torch.ones((1, self.image_height, self.image_width), device=self.data_device)

        else:
            self.image_width = image[0]
            self.image_height = image[1]
            self.original_image = None

        self.zfar = 100.0
        self.znear = 0.01

        self.trans = trans
        self.scale = scale

        self.world_view_transform = torch.tensor(getWorld2View2(R, T, trans, scale)).transpose(0, 1).cuda()
        if cyr != 0.0:
            self.cxr = cxr
            self.cyr = cyr
            self.projection_matrix = (
                getProjectionMatrixCV(znear=self.znear, zfar=self.zfar, fovX=self.FoVx, fovY=self.FoVy, cx=cxr, cy=cyr)
                .transpose(0, 1)
                .cuda()
            )
        else:
            self.projection_matrix = (
                getProjectionMatrix(znear=self.znear, zfar=self.zfar, fovX=self.FoVx, fovY=self.FoVy)
                .transpose(0, 1)
                .cuda()
            )
        self.full_proj_transform = (
            self.world_view_transform.unsqueeze(0).bmm(self.projection_matrix.unsqueeze(0))
        ).squeeze(0)
        self.camera_center = self.world_view_transform.inverse()[3, :3]

        self.camera_to_worlds = self.world_view_transform.T.inverse()
        if rayd is not None:
            projectinverse = self.projection_matrix.T.inverse()
            # camera2wold = self.world_view_transform.T.inverse()
            pixgrid = create_meshgrid(self.image_height, self.image_width, normalized_coordinates=False, device="cpu")[
                0
            ]
            pixgrid = pixgrid.cuda()  # H,W,

            xindx = pixgrid[:, :, 0]  # x
            yindx = pixgrid[:, :, 1]  # y

            ndcy, ndcx = pix2ndc(yindx, self.image_height), pix2ndc(xindx, self.image_width)
            ndcx = ndcx.unsqueeze(-1)
            ndcy = ndcy.unsqueeze(-1)  # * (-1.0)

            ndccamera = torch.cat((ndcx, ndcy, torch.ones_like(ndcy) * (1.0), torch.ones_like(ndcy)), 2)  # N,4

            projected = ndccamera @ projectinverse.T
            diretioninlocal = projected / projected[:, :, 3:]  # v

            direction = diretioninlocal[:, :, :3] @ self.camera_to_worlds[:3, :3].T
            rays_d = torch.nn.functional.normalize(direction, p=2.0, dim=-1)

            # rayo.permute(2, 0, 1).unsqueeze(0)
            self.rayo = self.camera_center.expand(rays_d.shape).permute(2, 0, 1).unsqueeze(0)
            self.rayd = rays_d.permute(2, 0, 1).unsqueeze(0)

        else:
            self.rayo = None
            self.rayd = None


class MiniCam:
    def __init__(self, width, height, fovy, fovx, znear, zfar, world_view_transform, full_proj_transform):
        self.image_width = width
        self.image_height = height
        self.FoVy = fovy
        self.FoVx = fovx
        self.znear = znear
        self.zfar = zfar
        self.world_view_transform = world_view_transform
        self.full_proj_transform = full_proj_transform
        view_inv = torch.inverse(self.world_view_transform)
        self.camera_center = view_inv[3][:3]


class Camerass(nn.Module):
    def __init__(
        self,
        colmap_id,
        R,
        T,
        FoVx,
        FoVy,
        image,
        gt_alpha_mask,
        image_name,
        uid,
        trans=np.array([0.0, 0.0, 0.0]),
        scale=1.0,
        data_device="cuda",
        near=0.01,
        far=100.0,
        timestamp=0.0,
        rayo=None,
        rayd=None,
        rays=None,
        cxr=0.0,
        cyr=0.0,
    ):
        super(Camerass, self).__init__()

        self.uid = uid
        self.colmap_id = colmap_id
        self.R = R
        self.T = T
        self.FoVx = FoVx
        self.FoVy = FoVy
        self.image_name = image_name
        self.timestamp = timestamp
        self.fisheyemapper = None

        try:
            self.data_device = torch.device(data_device)
        except Exception as e:
            print(e)
            print(f"[Warning] Custom device {data_device} failed, fallback to default cuda device")
            self.data_device = torch.device("cuda")

        # image is real image
        if not isinstance(image, tuple):
            if "camera_" not in image_name:
                self.original_image = image.clamp(0.0, 1.0).to(self.data_device)
            else:
                self.original_image = image.clamp(0.0, 1.0).half().to(self.data_device)
            print("read one")  # lazy loader?
            self.image_width = self.original_image.shape[2]
            self.image_height = self.original_image.shape[1]

        else:
            self.image_width = image[0]
            self.image_height = image[1]
            self.original_image = None

        self.image_width = 2 * self.image_width
        self.image_height = 2 * self.image_height  #

        self.zfar = 100.0
        self.znear = 0.01
        self.trans = trans
        self.scale = scale

        # w2c
        self.world_view_transform = torch.tensor(getWorld2View2(R, T, trans, scale)).transpose(0, 1).cuda()
        if cyr != 0.0:
            self.cxr = cxr
            self.cyr = cyr
            self.projection_matrix = (
                getProjectionMatrixCV(znear=self.znear, zfar=self.zfar, fovX=self.FoVx, fovY=self.FoVy, cx=cxr, cy=cyr)
                .transpose(0, 1)
                .cuda()
            )
        else:
            self.projection_matrix = (
                getProjectionMatrix(znear=self.znear, zfar=self.zfar, fovX=self.FoVx, fovY=self.FoVy)
                .transpose(0, 1)
                .cuda()
            )
        self.full_proj_transform = (
            self.world_view_transform.unsqueeze(0).bmm(self.projection_matrix.unsqueeze(0))
        ).squeeze(0)
        self.camera_center = self.world_view_transform.inverse()[3, :3]

        if rayd is not None:
            projectinverse = self.projection_matrix.T.inverse()
            camera2wold = self.world_view_transform.T.inverse()
            pixgrid = create_meshgrid(self.image_height, self.image_width, normalized_coordinates=False, device="cpu")[
                0
            ]
            pixgrid = pixgrid.cuda()  # H,W,

            xindx = pixgrid[:, :, 0]  # x
            yindx = pixgrid[:, :, 1]  # y

            ndcy, ndcx = pix2ndc(yindx, self.image_height), pix2ndc(xindx, self.image_width)
            ndcx = ndcx.unsqueeze(-1)
            ndcy = ndcy.unsqueeze(-1)  # * (-1.0)

            ndccamera = torch.cat((ndcx, ndcy, torch.ones_like(ndcy) * (1.0), torch.ones_like(ndcy)), 2)  # N,4

            projected = ndccamera @ projectinverse.T
            diretioninlocal = projected / projected[:, :, 3:]  #

            direction = diretioninlocal[:, :, :3] @ camera2wold[:3, :3].T
            rays_d = torch.nn.functional.normalize(direction, p=2.0, dim=-1)

            self.rayo = (
                self.camera_center.expand(rays_d.shape).permute(2, 0, 1).unsqueeze(0)
            )  # rayo.permute(2, 0, 1).unsqueeze(0)
            self.rayd = rays_d.permute(2, 0, 1).unsqueeze(0)  # rayd.permute(2, 0, 1).unsqueeze(0)
        else:
            self.rayo = None
            self.rayd = None


class Camera_4dsh:
    def __init__(self, colmap_id, cam_id, R, T, FoVx, FoVy, image, gt_alpha_mask,
                 image_name, uid,
                 trans=np.array([0.0, 0.0, 0.0]), scale=1.0, data_device="cuda", timestamp=0.0,
                 cx=-1, cy=-1, fl_x=-1, fl_y=-1, depth=None, mask=None, resolution=None, image_path=None, meta_only=False,
                 ):

        self.uid = uid
        self.cam_id = cam_id
        self.colmap_id = colmap_id
        self.R = R
        self.T = T
        self.FoVx = FoVx
        self.FoVy = FoVy
        self.image_name = image_name
        self.cx = cx
        self.cy = cy
        self.fl_x = fl_x
        self.fl_y = fl_y
        self.resolution = resolution
        self.image_path = image_path
        self.image = image
        self.gt_alpha_mask = gt_alpha_mask
        self.meta_only = meta_only
        self.coordinate = mask

        try:
            self.data_device = torch.device(data_device)
        except Exception as e:
            print(e)
            print(f"[Warning] Custom device {data_device} failed, fallback to default cuda device")
            self.data_device = torch.device("cuda")

        self.image_width = resolution[0]
        self.image_height = resolution[1]

        if not self.meta_only:
            if gt_alpha_mask is not None:
                self.image *= gt_alpha_mask.to(self.image.device)
            # else:
            #     self.image *= torch.ones((1, self.image_height, self.image_width), device=self.image.device)

        self.zfar = 100.0
        self.znear = 0.01
        self.ray_o = None
        self.ray_d = None

        self.trans = trans
        self.scale = scale

        self.world_view_transform = torch.tensor(getWorld2View2(R, T, trans, scale)).transpose(0, 1)  # colmap coordinate

        if cx > 0:
            self.projection_matrix = getProjectionMatrixCenterShift(self.znear, self.zfar, cx, cy, fl_x, fl_y, self.image_width, self.image_height).transpose(0, 1)
            if self.coordinate == 'opengl':
                self.projection_matrix[1][1] *= -1
        else:
            self.projection_matrix = getProjectionMatrix(znear=self.znear, zfar=self.zfar, fovX=self.FoVx,
                                                         fovY=self.FoVy).transpose(0, 1)
        self.full_proj_transform = (
            self.world_view_transform.unsqueeze(0).bmm(self.projection_matrix.unsqueeze(0))).squeeze(0)
        self.camera_center = self.world_view_transform.inverse()[3, :3]

        self.timestamp = timestamp

        self.camera_to_worlds = self.world_view_transform.T.inverse()

    def compute_rays(self):
        # grid = create_meshgrid(self.image_height, self.image_width, normalized_coordinates=False)[0] + 0.5
        # i, j = grid.unbind(-1)
        # pts_view = torch.stack(
        #     [(i - self.cx) / self.fl_x, (j - self.cy) / self.fl_y, torch.ones_like(i), torch.ones_like(i)], -1).to(
        #     self.data_device)
        # c2w = torch.linalg.inv(self.world_view_transform.transpose(0, 1))
        # pts_world = pts_view @ c2w.T
        # directions = pts_world[..., :3] - self.camera_center[None, None, :]
        # return self.camera_center[None, None], directions / torch.norm(directions, dim=-1, keepdim=True)
        method1 = False
        method2 = True
        method3 = False
        if method1:
            projectinverse = self.projection_matrix.T.inverse()
            pixgrid = create_meshgrid(self.image_height, self.image_width, normalized_coordinates=False, device="cpu")[0]
            # pixgrid = pixgrid.cuda()  # H,W,

            xindx = pixgrid[:, :, 0]  # x
            yindx = pixgrid[:, :, 1]  # y

            ndcy, ndcx = pix2ndc(yindx, self.image_height), pix2ndc(xindx, self.image_width)
            ndcx = ndcx.unsqueeze(-1)
            ndcy = ndcy.unsqueeze(-1)  # * (-1.0)

            ndccamera = torch.cat((ndcx, ndcy, torch.ones_like(ndcy) * (1.0), torch.ones_like(ndcy)), 2)  # N,4

            projected = ndccamera @ projectinverse.T
            diretioninlocal = projected / projected[:, :, 3:]  # v

            direction = diretioninlocal[:, :, :3] @ self.camera_to_worlds[:3, :3].T
            rays_d = torch.nn.functional.normalize(direction, p=2.0, dim=-1)

            # self.ray_d = rays_d.permute(2, 0, 1).unsqueeze(0)  # [1, 3, w, h]
            # self.ray_o = self.camera_center.expand(rays_d.shape).permute(2, 0, 1).unsqueeze(0)
            ray_d = rays_d.permute(1, 0, 2)  # [h, w ,3]
            ray_o = self.camera_center.expand(rays_d.shape)
        elif method2:
            grid = create_meshgrid(self.image_height, self.image_width, normalized_coordinates=False)[0] + 0.5
            i, j = grid.unbind(-1)
            pts_view = torch.stack(
                [(i - self.cx) / self.fl_x, (j - self.cy) / self.fl_y, torch.ones_like(i), torch.ones_like(i)], -1).to('cuda')
            # c2w = torch.linalg.inv(self.world_view_transform.transpose(0, 1))
            pts_world = pts_view @ self.camera_to_worlds.T
            # directions = pts_world[..., :3] - self.camera_center[None, None, :]
            directions = pts_world[..., :3]
            ray_d = directions / torch.norm(directions, dim=-1, keepdim=True)
            ray_o = self.camera_center.expand(ray_d.shape)
        elif method3:  # opengl
            grid = create_meshgrid(self.image_height, self.image_width, normalized_coordinates=False)[0] + 0.5
            i, j = grid.unbind(-1)
            pts_view = torch.stack(
                [(i - self.cx) / self.fl_x, (j - self.cy) / self.fl_y, torch.ones_like(i), torch.ones_like(i)], -1).to('cuda')
            c2w_ = self.camera_to_worlds.clone()
            c2w_[:3, 1:3] *= -1
            pts_world = pts_view @ c2w_.T
            directions = pts_world[..., :3] - self.camera_center[None, None, :]
            # directions = pts_world[..., :3]
            ray_d = directions / torch.norm(directions, dim=-1, keepdim=True)
            ray_o = self.camera_center.expand(ray_d.shape)
        return ray_o, ray_d


    def cuda(self):
        cuda_copy = deepcopy(self)
        for k, v in cuda_copy.__dict__.items():
            if isinstance(v, torch.Tensor):
                cuda_copy.__dict__[k] = v.to(cuda_copy.data_device)
        return cuda_copy