# MIT License

# Copyright (c) 2023 OPPO

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import tinycudann as tcnn
from simple_knn._C import distCUDA2
from edgegaussian_utils.hex_deformation import deform_network
from edgegaussian_utils.general_utils import AttrDict
from thirdparty.gaussian_splatting.utils.graphics_utils import BasicPointCloud

try:
    from mmcv.ops import knn
except:
    knn = None

def positional_encoding(positions, freqs):
    freq_bands = (2 ** torch.arange(freqs).float()).to(positions.device)  # (F,)
    pts = (positions[..., None] * freq_bands).reshape(
        positions.shape[:-1] + (freqs * positions.shape[-1],)
    )  # (..., DF)
    pts = torch.cat([torch.sin(pts), torch.cos(pts)], dim=-1)
    return pts

class Sandwich(nn.Module):
    def __init__(self, dim, outdim=3, bias=False):
        super(Sandwich, self).__init__()

        self.mlp1 = nn.Conv2d(dim, 6, kernel_size=1, bias=bias)  #

        self.mlp2 = nn.Conv2d(6, 3, kernel_size=1, bias=bias)
        self.relu = nn.ReLU()

        self.sigmoid = torch.nn.Sigmoid()

    def forward(self, input, rays, time=None):
        # input 1 x N x H x W
        albedo, spec, timefeature = input.chunk(3, dim=1)
        specular = torch.cat([spec, timefeature, rays], dim=1)  # default is 3+3 + 6
        specular = self.mlp1(specular)
        specular = self.relu(specular)
        specular = self.mlp2(specular)

        result = albedo + specular
        result = self.sigmoid(result)
        return result


class Sandwichnoact(nn.Module):
    def __init__(self, dim, outdim=3, bias=False):
        super(Sandwichnoact, self).__init__()

        # self.mlp2 = nn.Conv2d(11, 6, kernel_size=1, bias=bias) # double hidden layer..
        self.mlp1 = nn.Conv2d(12, 6, kernel_size=1, bias=bias)  # double hidden layer..

        self.mlp2 = nn.Conv2d(6, 3, kernel_size=1, bias=bias)
        self.relu = nn.ReLU()

    def forward(self, input, rays, time=None):
        albedo, spec, timefeature = input.chunk(3, dim=1)
        specular = torch.cat([spec, timefeature, rays], dim=1)  # 3+3 + 5
        specular = self.mlp1(specular)
        specular = self.relu(specular)
        specular = self.mlp2(specular)

        result = albedo + specular
        result = torch.clamp(result, min=0.0, max=1.0)
        return result

class RGBwithO(nn.Module):
    def __init__(self, dim, outdim=3, bias=False):
        super(RGBwithO, self).__init__()

        self.mlp1 = nn.Conv2d(dim, 6, kernel_size=1, bias=bias)  #

        self.mlp2 = nn.Conv2d(6, 3, kernel_size=1, bias=bias)
        self.relu = nn.ReLU()

        self.sigmoid = torch.nn.Sigmoid()

    def forward(self, input, rays, time=None):
        # input 1 x N x H x W
        albedo = input[:, :3, ...]  # 3
        albedo = torch.clamp(albedo, 0, 1)

        # spec = input[:, 3:6, ...]  # 3
        timefeature = input[:, 3:, ...]
        # specular = torch.cat([spec, timefeature, rays], dim=1)  # default is 3+3 + 6
        specular = torch.cat([timefeature, rays], dim=1)
        specular = self.mlp1(specular)
        specular = self.relu(specular)
        specular = self.mlp2(specular)

        result = albedo + specular
        result = self.sigmoid(result)
        return result


####### following are also good rgb model but not used in the paper, slower than sandwich, inspired by color shift in hyperreel
# remove sigmoid for immersive dataset
class RGBDecoderVRayShift(nn.Module):
    def __init__(self, dim, outdim=3, bias=False):
        super(RGBDecoderVRayShift, self).__init__()

        self.mlp1 = nn.Conv2d(dim, outdim, kernel_size=1, bias=bias)
        self.mlp2 = nn.Conv2d(15, outdim, kernel_size=1, bias=bias)
        self.mlp3 = nn.Conv2d(6, outdim, kernel_size=1, bias=bias)
        self.sigmoid = torch.nn.Sigmoid()

        self.dwconv1 = nn.Conv2d(9, 9, kernel_size=1, bias=bias)

    def forward(self, input, rays, t=None):
        x = self.dwconv1(input) + input
        albeado = self.mlp1(x)
        specualr = torch.cat([x, rays], dim=1)
        specualr = self.mlp2(specualr)

        finalfeature = torch.cat([albeado, specualr], dim=1)
        result = self.mlp3(finalfeature)
        result = self.sigmoid(result)
        return result


class TCNN_hashgrid_mlp(nn.Module):
    def __init__(self, n_input, n_output, num_levels, level_dim, log2_hashmap_size, base_resolution, desired_resolution, interpolation, n_neurons, n_hidden_layers):
        super().__init__()
        self.model = tcnn.NetworkWithInputEncoding(
            n_input_dims=n_input,
            n_output_dims=n_output,
            encoding_config={
                "otype": "HashGrid",
                "n_levels": num_levels,
                "n_features_per_level": level_dim,
                "log2_hashmap_size": log2_hashmap_size,
                "base_resolution": base_resolution,
                "per_level_scale": 2,  # np.exp2(np.log2(desired_resolution / num_levels) / (num_levels - 1)),
                "interpolation": "Smoothstep" if interpolation == 'smoothstep' else "Linear",
            },
            network_config={
                "otype": "FullyFusedMLP",
                "activation": "ReLU",
                "output_activation": "None",
                "n_neurons": n_neurons,
                "n_hidden_layers": n_hidden_layers,
            },
        )

    def forward(self, x):
        return self.model(x)


class TCNN_hashgrid(nn.Module):
    def __init__(self, num_levels, level_dim, log2_hashmap_size, base_resolution, desired_resolution, interpolation, n_input=4, **kwargs):
        super().__init__()
        self.encoder = tcnn.Encoding(
            n_input_dims=n_input,
            encoding_config={
                "otype": "HashGrid",
                "n_levels": num_levels,
                "n_features_per_level": level_dim,
                "log2_hashmap_size": log2_hashmap_size,
                "base_resolution": base_resolution,
                "per_level_scale": np.exp2(np.log2(desired_resolution / num_levels) / (num_levels - 1)),
                "interpolation": "Smoothstep" if interpolation == 'smoothstep' else "Linear",
            },
            dtype=torch.float32,
        )
        self.output_dim = self.encoder.n_output_dims  # patch

    def forward(self, x, bound=1, **kwargs):
        return self.encoder((x + bound) / (2 * bound))


class TCNN_mlp(nn.Module):
    def __init__(self, n_input, n_output, n_neurons, n_hidden_layers):
        super().__init__()
        self.model = tcnn.Network(
            n_input_dims=n_input,
            n_output_dims=n_output,
            network_config={
                "otype": "FullyFusedMLP",
                "activation": "ReLU",
                "output_activation": "None",
                "n_neurons": n_neurons,
                "n_hidden_layers": n_hidden_layers,
            },
            dtype=torch.float32,
        )

    def forward(self, x):
        return self.model(x)


class MLP(nn.Module):
    def __init__(self, dim_in, dim_out, dim_hidden, num_layers, bias=True, activation='relu'):
        super().__init__()
        self.dim_in = dim_in
        self.dim_out = dim_out
        self.dim_hidden = dim_hidden
        self.num_layers = num_layers
        self.activation = activation

        net = []
        for l in range(num_layers):

            in_dim = self.dim_in if l == 0 else self.dim_hidden[l-1]
            out_dim = self.dim_out if l == num_layers - 1 else self.dim_hidden[l]

            net.append(nn.Linear(in_dim, out_dim, bias=bias))

        self.net = nn.ModuleList(net)

    def forward(self, x):
        for l in range(self.num_layers):
            x = self.net[l](x)
            if l != self.num_layers - 1:
                if self.activation == 'relu':
                    x = F.relu(x, inplace=True)
                else:
                    x = torch.sigmoid(x)
        return x


class Fourier_reparam_linear(nn.Module):
    def __init__(self, in_features, out_features, high_freq_num=32, low_freq_num=32, phi_num=64, alpha=0.01):
        super(Fourier_reparam_linear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.high_freq_num = high_freq_num
        self.low_freq_num = low_freq_num
        self.phi_num = phi_num
        self.alpha = alpha
        self.bases = self.init_bases()
        self.lamb = self.init_lamb()
        self.bias = nn.Parameter(torch.Tensor(self.out_features, 1), requires_grad=True)
        self.init_bias()

    def init_bases(self):
        phi_set = np.array([2 * math.pi * i / self.phi_num for i in range(self.phi_num)])
        high_freq = np.array([i + 1 for i in range(self.high_freq_num)])
        low_freq = np.array([(i + 1) / self.low_freq_num for i in range(self.low_freq_num)])
        if len(low_freq) != 0:
            T_max = 2 * math.pi / low_freq[0]
        else:
            T_max = 2 * math.pi / min(high_freq)  # 取最大周期作为取点区间
        points = np.linspace(-T_max / 2, T_max / 2, self.in_features)
        bases = torch.Tensor((self.high_freq_num + self.low_freq_num) * self.phi_num, self.in_features)
        i = 0
        for freq in low_freq:
            for phi in phi_set:
                base = torch.tensor([math.cos(freq * x + phi) for x in points])
                bases[i, :] = base
                i += 1
        for freq in high_freq:
            for phi in phi_set:
                base = torch.tensor([math.cos(freq * x + phi) for x in points])
                bases[i, :] = base
                i += 1
        bases = self.alpha * bases
        bases = nn.Parameter(bases, requires_grad=False)
        return bases

    def init_lamb(self):
        self.lamb = torch.Tensor(self.out_features, (self.high_freq_num + self.low_freq_num) * self.phi_num)
        with torch.no_grad():
            m = (self.low_freq_num + self.high_freq_num) * self.phi_num
            for i in range(m):
                dominator = torch.norm(self.bases[i, :], p=2)
                self.lamb[:, i] = nn.init.uniform_(self.lamb[:, i], -np.sqrt(6 / m) / dominator, np.sqrt(6 / m) / dominator)
        self.lamb = nn.Parameter(self.lamb, requires_grad=True)
        return self.lamb

    def init_bias(self):
        with torch.no_grad():
            nn.init.zeros_(self.bias)

    def forward(self, x):
        weight = torch.matmul(self.lamb, self.bases)
        output = torch.matmul(x, weight.transpose(0, 1))
        output = output + self.bias.T
        return output


class param_MLP(nn.Module):
    # fourier reparameter
    def __init__(self, n_input_dims, n_output_dims, hidden_features, hidden_layers, high_freq_num, low_freq_num, phi_num, alpha):
        super(param_MLP, self).__init__()
        self.n_input_dims = n_input_dims
        self.n_output_dims = n_output_dims
        self.hidden_features = hidden_features
        self.high_freq_num = high_freq_num
        self.low_freq_num = low_freq_num
        self.phi_num = phi_num
        self.alpha = alpha
        layers=[]
        layers.append(nn.Linear(n_input_dims, hidden_features))
        layers.append(nn.ReLU())
        for _ in range(hidden_layers-1):
            layers.append(Fourier_reparam_linear(hidden_features, hidden_features, high_freq_num, low_freq_num, phi_num))
            layers.append(nn.ReLU())
        linear_layer = nn.Linear(hidden_features, n_output_dims)
        nn.init.xavier_uniform_(linear_layer.weight)  # Xavier
        layers.append(linear_layer)
        # layers.append(nn.Sigmoid())
        self.net = nn.Sequential(*layers)

    def forward(self,x):
        return self.net(x)


class ingp(nn.Module):
    def __init__(self, parameters):
        super().__init__()
        self.mlponly = parameters['mlponly'] if 'mlponly' in parameters.keys() else False
        self.specular_dim = parameters['specular_dim'] if 'specular_dim' in parameters.keys() else 3

        if not self.mlponly:
            self.bound = parameters['bound'] if 'bound' in parameters.keys() else 2
            self.max_level = 16

            self.encoder = TCNN_hashgrid(num_levels=16, level_dim=2, log2_hashmap_size=19, base_resolution=16,
                                         desired_resolution=2048 * self.bound, interpolation='linear', n_input=4)
            self.in_dim_color = self.encoder.output_dim
        else:
            self.in_dim_color = 4

        self.albedo_net = MLP(self.in_dim_color, self.specular_dim, parameters['albedo-hidden'], parameters['albedo-layers'], bias=False)
        self.in_dim_dir = 3  # without pe
        # self.specular_net = MLP(self.specular_dim + self.in_dim_dir, 3, parameters['specular-hidden'], 2, bias=False)

    def forward(self, xyz, rays, timestamp, shading='full'):
        time_fea = torch.full((xyz.shape[0], 1), timestamp, device=xyz.device)
        # feature = torch.cat([xyz, time_fea], dim=-1)
        xyzt = torch.cat([xyz, time_fea], dim=-1)
        if not self.mlponly:
            feature = self.encoder(xyzt, bound=self.bound, max_level=self.max_level)
            # feature = torch.cat([features_dc, feature], dim=-1)
        else:
            feature = xyzt
        feature = self.albedo_net(feature)
        feature = torch.sigmoid(feature)

        # albedo = feature[..., :3]
        albedo = feature

        if shading == 'albedo':
            return albedo, None
        # else:
        #     specular = self.specular_net(torch.cat([rays, feature], dim=-1))
        #     specular = torch.sigmoid(specular)
        #     if shading == 'specular':
        #         return None, specular
        #     else:
        #         return albedo, specular


class pred_pos_static(nn.Module):
    def __init__(self, parameters):
        super().__init__()
        self.bound = parameters['bound'] if 'bound' in parameters.keys() else 2
        self.max_level = 16

        self.encoder = TCNN_hashgrid(num_levels=16, level_dim=2, log2_hashmap_size=19, base_resolution=16,
                                           desired_resolution=2048 * self.bound, interpolation='linear', n_input=3)

        self.pos_in_dim = self.encoder.output_dim
        self.feature_net = MLP(self.pos_in_dim, parameters['output'], parameters['hidden'], parameters['layers'], bias=False, activation='relu')
        #
        # self.encoder = TCNN_hashgrid_mlp(n_input=4, n_output=3, num_levels=16, level_dim=4, log2_hashmap_size=19, base_resolution=16,
        #                                    desired_resolution=2048 * self.bound, interpolation='linear', n_neurons=64, n_hidden_layers=4)

    def forward(self, xyz):
        feature = self.encoder(xyz.detach(), bound=self.bound, max_level=self.max_level)
        output = self.feature_net(feature)
        # output = self.encoder(feature.detach())
        return output


class nerfTomesh(nn.Module):
    def __init__(self, parameters):
        super().__init__()
        self.mlponly = parameters['mlponly'] if 'mlponly' in parameters.keys() else False
        self.specular_dim = parameters['specular_dim'] if 'specular_dim' in parameters.keys() else 3

        self.bound = parameters['bound'] if 'bound' in parameters.keys() else 2
        self.max_level = 16

        self.encoder = TCNN_hashgrid(num_levels=16, level_dim=2, log2_hashmap_size=19, base_resolution=16,
                                     desired_resolution=2048 * self.bound, interpolation='linear', n_input=3)
        self.in_dim_color = self.encoder.output_dim

        self.albedo_net = MLP(self.in_dim_color, self.specular_dim, parameters['albedo-hidden'], parameters['albedo-layers'], bias=False)
        self.in_dim_dir = 3  # without pe
        # self.specular_net = MLP(self.specular_dim + self.in_dim_dir, 3, parameters['specular-hidden'], 2, bias=False)

    def forward(self, xyz, rays, shading='full'):
        feature = self.encoder(xyz, bound=self.bound, max_level=self.max_level)
        feature = self.albedo_net(feature)
        feature = torch.sigmoid(feature)

        # albedo = feature[..., :3]
        albedo = feature

        # if albedo_net very larger than specular_net, the grad of albedo_net will be zero
        if shading == 'albedo':
            return albedo.clamp(0., 1.), None
        # else:
        #     specular = self.specular_net(torch.cat([feature, rays], dim=-1))
        #     specular = torch.sigmoid(specular)
        #     if shading == 'specular':
        #         return specular.clamp(0., 1.), None
        #     else:
        #         color = (albedo + specular).clamp(0., 1.)
        #         return color, specular


class SphericalGaussian(nn.Module):
    # from BakedSDF
    def __init__(self, parameters):
        super().__init__()
        self.specular_dim = parameters['specular_dim'] if 'specular_dim' in parameters.keys() else 3

        self.bound = parameters['bound'] if 'bound' in parameters.keys() else 2
        self.max_level = 16

        self.encoder = TCNN_hashgrid(num_levels=16, level_dim=2, log2_hashmap_size=19, base_resolution=16,
                                     desired_resolution=2048 * self.bound, interpolation='linear', n_input=3)
        self.in_dim_color = self.encoder.output_dim
        self.albedo_net = MLP(self.in_dim_color, self.specular_dim, parameters['albedo-hidden'], parameters['albedo-layers'], bias=False)
        # self.albedo_net = param_MLP(self.in_dim_color, self.specular_dim, 64, 2, 32, 32, 64, 0.01)

        self.gaussian_decoder = TCNN_hashgrid(num_levels=16, level_dim=2, log2_hashmap_size=19, base_resolution=16,
                                              desired_resolution=2048 * self.bound, interpolation='linear', n_input=3)
        # self.in_dim_dir = 3  # without pe
        self.color_level = 2
        self.specular_net = MLP(self.in_dim_color, 7*self.color_level, parameters['specular-hidden'], 2, bias=False)
        # self.specular_net = param_MLP(self.in_dim_color, 7*self.color_level, 64, 2, 32, 32, 64, 0.01)

    def train_albedo(self, xyz):
        feature = self.encoder(xyz, bound=self.bound, max_level=self.max_level)
        albedo = self.albedo_net(feature)
        albedo = torch.sigmoid(albedo)
        return albedo

    def train_specular(self, xyz, dirs, faces, frag):
        # vert SphericalGaussian
        specular_feature = self.gaussian_decoder(xyz.detach())
        specular_feature = self.specular_net(specular_feature)
        specular_feature = specular_feature.reshape((-1, self.color_level, 7))
        specular = self.spherical_gaussian(dirs, specular_feature)
        return specular

    def train_all(self, xyz, dirs, faces, frag):
        feature = self.encoder(xyz, bound=self.bound, max_level=self.max_level)
        albedo = self.albedo_net(feature)
        albedo = torch.sigmoid(albedo)

        # face SphericalGaussian
        # specular_feature = self.gaussian_decoder(faces.detach())
        # specular_feature = self.specular_net(specular_feature)  # face specular
        # view_space_specular_feature = specular_feature[frag.int()]
        # view_space_specular_feature = view_space_specular_feature.squeeze(1).reshape((-1, self.color_level, 7))
        # specular = self.spherical_gaussian(dirs, view_space_specular_feature)

        # vert SphericalGaussian
        specular_feature = self.gaussian_decoder(xyz.detach())
        specular_feature = self.specular_net(specular_feature)
        specular_feature = specular_feature.reshape((-1, self.color_level, 7))
        specular = self.spherical_gaussian(dirs, specular_feature)
        color = (albedo + specular).clamp(0., 1.)

        return color, specular

    def forward(self, xyz, dirs, faces=None, frag=None, shading='full'):
        if shading == 'albedo':
            albedo = self.train_albedo(xyz)
            return albedo.clamp(0., 1.), None
        elif shading == 'full':
            color, specular = self.train_all(xyz, dirs, faces, frag)
            return color, specular
        elif shading == 'fa':
            with torch.no_grad():
                albedo = self.train_albedo(xyz)
            specular = self.train_specular(xyz, dirs, faces, frag)
            color = (albedo + specular).clamp(0., 1.)
            return color, specular
        elif shading == 'fs':
            albedo = self.train_albedo(xyz)
            with torch.no_grad():
                specular = self.train_specular(xyz, dirs, faces, frag)
            color = (albedo + specular).clamp(0., 1.)
            return color, specular
        else:
            print('shading method not impl!')
            import sys
            sys.exit(0)

    def spherical_gaussian(self, viewdirs: torch.Tensor, lgtSGs: torch.Tensor, quantitize=False) -> torch.Tensor:
        """
        Calculate the specular component of a Spherical Gaussian (SG) model.

        Args:
            viewdirs (torch.Tensor): The direction vector, in a shape of [N, 3]
            lgtSGs (torch.Tensor): The parameter of the SGs, in a shape of [N, sg_blob_num, 9]

        Returns:
            torch.Tensor: The specular component, in a shape of [N, 3]
        """

        viewdirs = viewdirs.unsqueeze(-2)  # [..., 1, 3]

        lgtSGLobes = lgtSGs[..., :3] / (torch.norm(lgtSGs[..., :3], dim=-1, keepdim=True))  # (-1, 1), [N, sg_blob_num, 3]
        lgtSGLambdas = torch.abs(lgtSGs[..., 3:4])  # positive values, [N, sg_blob_num, 1]
        lgtSGMus = torch.sigmoid(lgtSGs[..., 4:7])  # (0, 1), [N, sg_blob_num, 3]

        # TODO: Fix the quantization error
        def quantize_and_clip(values):
            values = values * 255
            # values = torch.round(values)
            # values = torch.clamp(values, 0, 255)
            return values

        if quantitize:
            lgtSGLobes = quantize_and_clip((lgtSGLobes + 1) / 2) * (2.0 / 255) - 1
            lgtSGMus = quantize_and_clip(lgtSGMus) / 255
            lgtSGLambdas = 100 * quantize_and_clip(lgtSGLambdas / 100) / 255

        specular = lgtSGMus * torch.exp(lgtSGLambdas * (torch.sum(viewdirs * lgtSGLobes, dim=-1, keepdim=True) - 1.))
        specular = torch.sum(specular, dim=-2)  # [..., 3]

        return specular


class TimeInstantSphericalGaussian(nn.Module):
    # from BakedSDF
    def __init__(self, parameters):
        super().__init__()
        self.specular_dim = parameters['specular_dim'] if 'specular_dim' in parameters.keys() else 3

        self.bound = parameters['bound'] if 'bound' in parameters.keys() else 2
        self.max_level = 16

        self.encoder = TCNN_hashgrid(num_levels=16, level_dim=2, log2_hashmap_size=19, base_resolution=16,
                                     desired_resolution=2048 * self.bound, interpolation='linear', n_input=4)
        self.in_dim_color = self.encoder.output_dim
        self.albedo_net = MLP(self.in_dim_color, self.specular_dim, parameters['albedo-hidden'], parameters['albedo-layers'], bias=False)
        # self.albedo_net = param_MLP(self.in_dim_color, self.specular_dim, 64, 2, 32, 32, 64, 0.01)

        self.gaussian_decoder = TCNN_hashgrid(num_levels=16, level_dim=2, log2_hashmap_size=19, base_resolution=16,
                                              desired_resolution=2048 * self.bound, interpolation='linear', n_input=4)
        # self.in_dim_dir = 3  # without pe
        self.color_level = 2
        self.specular_net = MLP(self.in_dim_color, 7*self.color_level, parameters['specular-hidden'], 2, bias=False)
        # self.specular_net = param_MLP(self.in_dim_color, 7*self.color_level, 64, 2, 32, 32, 64, 0.01)

    def train_albedo(self, xyz, timeslice):
        time_input = torch.full((xyz.shape[0], 1), timeslice, device=xyz.device)
        xyzt = torch.cat([xyz, time_input], dim=-1)
        feature = self.encoder(xyzt, bound=self.bound, max_level=self.max_level)
        # feature = self.encoder_set[timeslice](xyzt, bound=self.bound, max_level=self.max_level)
        albedo = self.albedo_net(feature)
        albedo = torch.sigmoid(albedo)
        return albedo

    def train_specular(self, xyz, dirs, timeslice):
        # vert SphericalGaussian
        time_input = torch.full((xyz.shape[0], 1), timeslice, device=xyz.device)
        xyzt = torch.cat([xyz, time_input], dim=-1)
        specular_feature = self.gaussian_decoder(xyzt.detach())
        # specular_feature = self.gaussian_decoder_set[timeslice](xyzt.detach(), bound=self.bound, max_level=self.max_level)
        specular_feature = self.specular_net(specular_feature)
        specular_feature = specular_feature.reshape((-1, self.color_level, 7))
        specular = self.spherical_gaussian(dirs, specular_feature)
        return specular

    def train_all(self, xyz, dirs, timeslice):
        time_input = torch.full((xyz.shape[0], 1), timeslice, device=xyz.device)
        xyzt = torch.cat([xyz, time_input], dim=-1)
        feature = self.encoder(xyzt, bound=self.bound, max_level=self.max_level)
        # feature = self.encoder_set[timeslice](xyzt, bound=self.bound, max_level=self.max_level)
        albedo = self.albedo_net(feature)
        albedo = torch.sigmoid(albedo)

        # face SphericalGaussian
        # specular_feature = self.gaussian_decoder(faces.detach())
        # specular_feature = self.specular_net(specular_feature)  # face specular
        # view_space_specular_feature = specular_feature[frag.int()]
        # view_space_specular_feature = view_space_specular_feature.squeeze(1).reshape((-1, self.color_level, 7))
        # specular = self.spherical_gaussian(dirs, view_space_specular_feature)

        # vert SphericalGaussian
        specular_feature = self.gaussian_decoder(xyzt.detach())
        # specular_feature = self.gaussian_decoder_set[timeslice](xyzt.detach(), bound=self.bound, max_level=self.max_level)
        specular_feature = self.specular_net(specular_feature)
        specular_feature = specular_feature.reshape((-1, self.color_level, 7))
        specular = self.spherical_gaussian(dirs, specular_feature)
        color = (albedo + specular).clamp(0., 1.)

        return color, specular

    def forward(self, xyz, dirs, timeslice, faces=None, frag=None, shading='full'):
        # time_input = torch.full((xyz.shape[0], 1), timeslice, device=xyz.device)
        if shading == 'albedo':
            albedo = self.train_albedo(xyz, timeslice)
            return albedo.clamp(0., 1.), None
        elif shading == 'full':
            color, specular = self.train_all(xyz, dirs, timeslice)
            return color, specular
        elif shading == 'fa':
            with torch.no_grad():
                albedo = self.train_albedo(xyz, timeslice)
            specular = self.train_specular(xyz, dirs, timeslice)
            color = (albedo + specular).clamp(0., 1.)
            return color, specular
        elif shading == 'fs':
            albedo = self.train_albedo(xyz, timeslice)
            with torch.no_grad():
                specular = self.train_specular(xyz, dirs, timeslice)
            color = (albedo + specular).clamp(0., 1.)
            return color, specular
        else:
            print('shading method not impl!')
            import sys
            sys.exit(0)

    def spherical_gaussian(self, viewdirs: torch.Tensor, lgtSGs: torch.Tensor, quantitize=False) -> torch.Tensor:
        """
        Calculate the specular component of a Spherical Gaussian (SG) model.

        Args:
            viewdirs (torch.Tensor): The direction vector, in a shape of [N, 3]
            lgtSGs (torch.Tensor): The parameter of the SGs, in a shape of [N, sg_blob_num, 9]

        Returns:
            torch.Tensor: The specular component, in a shape of [N, 3]
        """

        viewdirs = viewdirs.unsqueeze(-2)  # [..., 1, 3]

        lgtSGLobes = lgtSGs[..., :3] / (torch.norm(lgtSGs[..., :3], dim=-1, keepdim=True))  # (-1, 1), [N, sg_blob_num, 3]
        lgtSGLambdas = torch.abs(lgtSGs[..., 3:4])  # positive values, [N, sg_blob_num, 1]
        lgtSGMus = torch.sigmoid(lgtSGs[..., 4:7])  # (0, 1), [N, sg_blob_num, 3]

        # TODO: Fix the quantization error
        def quantize_and_clip(values):
            values = values * 255
            # values = torch.round(values)
            # values = torch.clamp(values, 0, 255)
            return values

        if quantitize:
            lgtSGLobes = quantize_and_clip((lgtSGLobes + 1) / 2) * (2.0 / 255) - 1
            lgtSGMus = quantize_and_clip(lgtSGMus) / 255
            lgtSGLambdas = 100 * quantize_and_clip(lgtSGLambdas / 100) / 255

        specular = lgtSGMus * torch.exp(lgtSGLambdas * (torch.sum(viewdirs * lgtSGLobes, dim=-1, keepdim=True) - 1.))
        specular = torch.sum(specular, dim=-2)  # [..., 3]

        return specular


class HexPlaneSphericalGaussian(nn.Module):
    # from BakedSDF
    def __init__(self, params):
        super().__init__()
        from edgegaussian_utils.hex_encoder import encoder_network

        args = AttrDict({
            'net_width': 128,
            'timebase_pe': 4,
            'defor_depth': 0,
            'posebase_pe': 10,
            'scale_rotation_pe': 2,
            'opacity_pe': 2,
            'timenet_width': 64,
            'timenet_output': 32,
            'bounds': 1.6,
            'kplanes_config': {
                 'grid_dimensions': 2,
                 'input_coordinate_dim': 4,
                 'output_coordinate_dim': 16,
                 'resolution': [64, 64, 64, 150]
            },
            'multires': [1, 2],
            'no_grid': False,
            'empty_voxel': False,
            'grid_pe': 0,
            'render_process': False,
            'static_mlp': False,
            'apply_rotation': False
        })

        self.hex_encoder = encoder_network(args)

        self.albedo_net = MLP(args.net_width, 3, [128], 2, bias=False)
        # self.albedo_net = param_MLP(self.in_dim_color, self.specular_dim, 64, 2, 32, 32, 64, 0.01)

        self.color_level = 2
        self.specular_net = MLP(args.net_width, 6*self.color_level, [128, 128], 3, bias=False)
        # self.specular_net = param_MLP(self.in_dim_color, 7*self.color_level, 64, 2, 32, 32, 64, 0.01)

    def train_albedo(self, feature):
        albedo = self.albedo_net(feature)
        albedo = torch.sigmoid(albedo)
        return albedo

    def train_specular(self, feature, dirs):
        # vert SphericalGaussian
        specular_feature = self.specular_net(feature)
        specular_feature = specular_feature.reshape((-1, self.color_level, 7))
        specular = self.spherical_gaussian(dirs, specular_feature)
        return specular

    def train_all(self, feature, dirs):
        albedo = self.albedo_net(feature)
        albedo = torch.sigmoid(albedo)

        # vert SphericalGaussian
        specular_feature = self.specular_net(feature)
        specular_feature = specular_feature.reshape((-1, self.color_level, 6))
        specular = self.spherical_gaussian2(dirs, specular_feature)
        color = (albedo + specular).clamp(0., 1.)

        return color, specular

    def eval_all(self, feature):
        albedo = self.albedo_net(feature)
        albedo = torch.sigmoid(albedo)
        specular_feature = self.specular_net(feature)
        specular_feature = torch.sigmoid(specular_feature).reshape((-1, self.color_level, 6))
        return albedo, specular_feature

    def forward(self, xyz, dirs, time_sel, shading='full'):
        time_input = torch.full((xyz.shape[0], 1), time_sel, device=xyz.device)
        feature = self.hex_encoder(xyz, dirs, time_input)

        if shading == 'albedo':
            albedo = self.train_albedo(feature)
            return albedo.clamp(0., 1.), None
        elif shading == 'full':
            color, specular = self.train_all(feature, dirs)
            return color, specular
        elif shading == 'fa':
            with torch.no_grad():
                albedo = self.train_albedo(feature)
            specular = self.train_specular(feature, dirs)
            color = (albedo + specular).clamp(0., 1.)
            return color, specular
        elif shading == 'fs':
            albedo = self.train_albedo(feature)
            with torch.no_grad():
                specular = self.train_specular(feature, dirs)
            color = (albedo + specular).clamp(0., 1.)
            return color, specular
        elif shading == 'feat':
            return self.eval_all(feature)
        else:
            raise Exception("Shading method not impl!")

    def spherical_gaussian(self, viewdirs: torch.Tensor, lgtSGs: torch.Tensor, quantitize=True) -> torch.Tensor:
        """
        Calculate the specular component of a Spherical Gaussian (SG) model.

        Args:
            viewdirs (torch.Tensor): The direction vector, in a shape of [N, 3]
            lgtSGs (torch.Tensor): The parameter of the SGs, in a shape of [N, sg_blob_num, 9]

        Returns:
            torch.Tensor: The specular component, in a shape of [N, 3]
        """

        viewdirs = viewdirs.unsqueeze(-2)  # [..., 1, 3]

        lgtSGLobes = lgtSGs[..., :3] / (torch.norm(lgtSGs[..., :3], dim=-1, keepdim=True))  # (-1, 1), [N, sg_blob_num, 3]
        lgtSGLambdas = torch.abs(lgtSGs[..., 3:4])  # positive values, [N, sg_blob_num, 1]
        lgtSGMus = torch.sigmoid(lgtSGs[..., 4:7])  # (0, 1), [N, sg_blob_num, 3]

        # TODO: Fix the quantization error
        def quantize_and_clip(values):
            values = values * 255
            # values = torch.round(values)
            # values = torch.clamp(values, 0, 255)
            return values

        if quantitize:
            lgtSGLobes = quantize_and_clip((lgtSGLobes + 1) / 2) * (2.0 / 255) - 1
            lgtSGMus = quantize_and_clip(lgtSGMus) / 255
            lgtSGLambdas = 100 * quantize_and_clip(lgtSGLambdas / 100) / 255

        specular = lgtSGMus * torch.exp(lgtSGLambdas * (torch.sum(viewdirs * lgtSGLobes, dim=-1, keepdim=True) - 1.))
        specular = torch.sum(specular, dim=-2)  # [..., 3]

        return specular

    def spherical_gaussian2(self, viewdirs: torch.Tensor, lgtSGs: torch.Tensor, quantitize=True) -> torch.Tensor:
        """
        Calculate the specular component of a Spherical Gaussian (SG) model.

        Args:
            viewdirs (torch.Tensor): The direction vector, in a shape of [N, 3]
            lgtSGs (torch.Tensor): The parameter of the SGs, in a shape of [N, sg_blob_num, 9]

        Returns:
            torch.Tensor: The specular component, in a shape of [N, 3]
        """

        viewdirs = viewdirs.unsqueeze(-2)  # [..., 1, 3]
        # lgtSGs = torch.sigmoid(lgtSGs)
        lgtSGLobes = lgtSGs[..., :3] / (torch.norm(lgtSGs[..., :3], dim=-1, keepdim=True))  # (-1, 1), [N, sg_blob_num, 3]
        # lgtSGLambdas = torch.abs(lgtSGs[..., 3:4])  # positive values, [N, sg_blob_num, 1]
        lgtSGMus = torch.sigmoid(lgtSGs[..., 3:6])  # (0, 1), [N, sg_blob_num, 3]
        # lgtSGMus = lgtSGs[..., 3:6]

        # TODO: Fix the quantization error
        def quantize_and_clip(values):
            values = values * 255
            # values = torch.round(values)
            # values = torch.clamp(values, 0, 255)
            return values

        if quantitize:
            # lgtSGLobes = quantize_and_clip(lgtSGLobes) / 255
            lgtSGLobes = quantize_and_clip((lgtSGLobes + 1) / 2) * (2.0 / 255) - 1
            lgtSGMus = quantize_and_clip(lgtSGMus) / 255
            # lgtSGLambdas = 100 * quantize_and_clip(lgtSGLambdas / 100) / 255

        specular = lgtSGMus * torch.exp((viewdirs * lgtSGLobes - 1) / 0.01)
        specular = torch.sum(specular, dim=-2)  # [..., 3]

        return specular


class Texture_Net(nn.Module):
    def __init__(self, parameters):
        super().__init__()
        self.specular_dim = parameters['specular_dim'] if 'specular_dim' in parameters.keys() else 3

        self.in_dim_dir = 3  # without pe
        self.specular_net = MLP(self.specular_dim + self.in_dim_dir, 3, parameters['specular-hidden'], 2, bias=False)

    def forward(self, rgbs, rays):
        color = self.specular_net(torch.cat([rays, rgbs], dim=-1))
        color = torch.sigmoid(color)
        color = rgbs + color
        return color.clamp(0., 1.), None


class pred_pos_color(nn.Module):
    def __init__(self, parameters):
        super().__init__()
        self.specular_dim = parameters['specular_dim'] if 'specular_dim' in parameters.keys() else 3

        self.bound = parameters['bound'] if 'bound' in parameters.keys() else 2
        self.max_level = 16

        self.encoder_pos = TCNN_hashgrid(num_levels=16, level_dim=2, log2_hashmap_size=19, base_resolution=16,
                                           desired_resolution=2048 * self.bound, interpolation='linear')
        self.pos_in_dim = self.encoder_pos.output_dim

        self.feature_net = MLP(self.pos_in_dim, 3, [32], 2, bias=False, activation='sigmoid')
        self.position_prediction = MLP(3+3, 3, [16], 2, bias=False, activation='sigmoid')

        self.encoder_color = TCNN_hashgrid(num_levels=16, level_dim=2, log2_hashmap_size=19, base_resolution=16,
                                           desired_resolution=2048 * self.bound, interpolation='linear')
        self.color_in_dim = self.encoder_color.output_dim

        self.albedo_net = MLP(3 + self.color_in_dim, self.specular_dim, parameters['albedo-hidden'], parameters['albedo-layers'], bias=False)
        self.in_dim_dir = 3  # without pe
        self.specular_net = MLP(self.specular_dim + self.in_dim_dir, 3, parameters['specular-hidden'], 2, bias=False)

    def forward(self, xyz, features_dc, n_cam_center, time_fea, iteration=None, shading='color'):
        feature = torch.cat([xyz, time_fea], dim=-1)
        # pred position
        # if iteration is not None and iteration >= 1800:
        pos_feature = self.encoder_pos(feature.detach(), bound=self.bound, max_level=self.max_level)
        pos_feature = self.feature_net(pos_feature)
        pos_feature = torch.cat([pos_feature, xyz], dim=-1)
        pos_delta = self.position_prediction(pos_feature)
        new_positions = xyz + pos_delta
        if shading == 'none':
            return pos_delta, new_positions, None

        # pred color
        color_feature = self.encoder_color(feature, bound=self.bound, max_level=self.max_level)
        albedo = self.albedo_net(torch.cat([features_dc, color_feature], dim=-1))
        dir_pp = (xyz - n_cam_center).detach()  # using original position of gaussians rather than deformed location
        dir_pp = dir_pp / dir_pp.norm(dim=1, keepdim=True)
        color = self.specular_net(torch.cat([dir_pp, albedo], dim=-1))
        color = torch.sigmoid(color)
        color = albedo + color
        return new_positions, color


class pred_pos_color_co(nn.Module):
    def __init__(self, parameters):
        super().__init__()
        self.specular_dim = parameters['specular_dim'] if 'specular_dim' in parameters.keys() else 3

        self.bound = parameters['bound'] if 'bound' in parameters.keys() else 2
        self.max_level = 16

        self.encoder = TCNN_hashgrid(num_levels=16, level_dim=2, log2_hashmap_size=19, base_resolution=16,
                                           desired_resolution=2048 * self.bound, interpolation='linear')
        self.in_dim = self.encoder.output_dim

        self.position_prediction = MLP(3+self.in_dim, 3, [16], 2, bias=False, activation='sigmoid')

        self.albedo_net = MLP(3 + self.in_dim, self.specular_dim, parameters['albedo-hidden'], parameters['albedo-layers'], bias=False)
        self.in_dim_dir = 3  # without pe
        self.specular_net = MLP(self.specular_dim + self.in_dim_dir, 3, parameters['specular-hidden'], 2, bias=False)

    def forward(self, xyz, features_dc, n_cam_center, time_fea, iteration=None, shading='color'):
        feature = torch.cat([xyz, time_fea], dim=-1)
        feature = self.encoder(feature, bound=self.bound, max_level=self.max_level)

        # pred position
        pos_feature = torch.cat([xyz, feature], dim=-1)
        pos_delta = self.position_prediction(pos_feature)
        new_positions = xyz + pos_delta
        if shading == 'none':
            return pos_delta, new_positions, None

        # pred color
        albedo = self.albedo_net(torch.cat([features_dc, feature], dim=-1))
        dir_pp = (xyz - n_cam_center).detach()  # using original position of gaussians rather than deformed location
        dir_pp = dir_pp / dir_pp.norm(dim=1, keepdim=True)
        color = self.specular_net(torch.cat([dir_pp, albedo], dim=-1))
        color = torch.sigmoid(color)
        color = albedo + color
        return new_positions, color


class pred_pos(nn.Module):
    def __init__(self, parameters):
        super().__init__()
        self.bound = parameters['bound'] if 'bound' in parameters.keys() else 2
        self.max_level = 16

        self.encoder = TCNN_hashgrid(num_levels=16, level_dim=2, log2_hashmap_size=19, base_resolution=16,
                                           desired_resolution=2048 * self.bound, interpolation='linear')

        self.pos_in_dim = self.encoder.output_dim
        self.feature_net = MLP(self.pos_in_dim, parameters['output'], parameters['hidden'], parameters['layers'], bias=False, activation='relu')
        #
        # self.encoder = TCNN_hashgrid_mlp(n_input=4, n_output=3, num_levels=16, level_dim=4, log2_hashmap_size=19, base_resolution=16,
        #                                    desired_resolution=2048 * self.bound, interpolation='linear', n_neurons=64, n_hidden_layers=4)

    def forward(self, xyz, timestamp, iteration=None):
        time_fea = torch.full((xyz.shape[0], 1), timestamp, device=xyz.device)
        feature = torch.cat([xyz, time_fea], dim=-1)
        feature = self.encoder(feature.detach(), bound=self.bound, max_level=self.max_level)
        output = self.feature_net(feature)
        # output = self.encoder(feature.detach())
        return output


class pred_pos_6(nn.Module):
    def __init__(self, parameters):
        super().__init__()
        self.bound = parameters['bound'] if 'bound' in parameters.keys() else 2
        self.max_level = 16

        # self.encoder = TCNN_hashgrid(num_levels=16, level_dim=2, log2_hashmap_size=19, base_resolution=16,
        #                                    desired_resolution=2048 * self.bound, interpolation='linear', n_input=3)
        # self.pos_in_dim = self.encoder.output_dim
        self.pos_in_dim = 6

        self.feature_net = MLP(self.pos_in_dim, 3, [64, 128, 64], 4, bias=False, activation='relu')

    def forward(self, xyz_diff):
        feature = xyz_diff
        # feature = self.encoder(feature, bound=self.bound, max_level=self.max_level)
        output = self.feature_net(feature)
        return output


class pred_gaussian(nn.Module):
    def __init__(self, parameters):
        super().__init__()
        self.bound = parameters['bound'] if 'bound' in parameters.keys() else 2
        self.max_level = 16

        self.encoder_dict = {}
        # for i in range(0, 30):
        #     encoder = TCNN_hashgrid(num_levels=16, level_dim=2, log2_hashmap_size=19, base_resolution=16,
        #                                    desired_resolution=2048 * self.bound, interpolation='linear')
        #     self.encoder_dict[i] = encoder
        # self.pos_in_dim = self.encoder_dict[0].output_dim
        self.encoder = TCNN_hashgrid(num_levels=16, level_dim=2, log2_hashmap_size=19, base_resolution=16,
                                     desired_resolution=2048 * self.bound, interpolation='linear')
        self.pos_in_dim = self.encoder.output_dim
        self.pos_net = MLP(self.pos_in_dim, 3, parameters['hidden2'], parameters['layers'], bias=False, activation='relu')
        self.rotation_net = MLP(self.pos_in_dim, 4, parameters['hidden2'], parameters['layers'], bias=False, activation='relu')
        self.scale_net = MLP(self.pos_in_dim, 3, parameters['hidden2'], parameters['layers'], bias=False, activation='relu')
        self.opacity_net = MLP(self.pos_in_dim, 1, parameters['hidden2'], parameters['layers'], bias=False, activation='relu')
        self.sh_net = MLP(self.pos_in_dim, 16*3, parameters['hidden2'], parameters['layers'], bias=False, activation='relu')

    def forward(self, xyz, time_fea, pred_xyz, pred_rot, pred_sca, pred_opa, pred_shs):
        time_fea = torch.full((xyz.shape[0], 1), time_fea, device=xyz.device)
        feature = torch.cat([xyz, time_fea], dim=-1)
        # feature = self.encoder_dict[idx](feature, bound=self.bound, max_level=self.max_level)
        feature = self.encoder(feature, bound=self.bound, max_level=self.max_level)

        pos_delta = None
        rotation_delta = None
        scale_delta = None
        opacity_delta = None
        sh_delta = None
        if pred_xyz:
            pos_delta = self.pos_net(feature)
        if pred_rot:
            rotation_delta = self.rotation_net(feature)
        if pred_sca:
            scale_delta = self.scale_net(feature)
        if pred_opa:
            opacity_delta = self.opacity_net(feature)
        if pred_shs:
            sh_delta = self.sh_net(feature)

        return pos_delta, rotation_delta, scale_delta, opacity_delta, sh_delta

class control_net(nn.Module):
    def __init__(self, parameters):
        super().__init__()
        self.bound = parameters['bound'] if 'bound' in parameters.keys() else 2
        self.max_level = 16

        self.encoder = TCNN_hashgrid(num_levels=16, level_dim=2, log2_hashmap_size=19, base_resolution=16,
                                           desired_resolution=2048 * self.bound, interpolation='linear')
        self.pos_in_dim = self.encoder.output_dim

        self.feature_net = MLP(self.pos_in_dim, 3, [64, 128, 64], 4, bias=False, activation='relu')

    def forward(self, xyz, timestamp):
        time_fea = torch.full((xyz.shape[0], 1), timestamp, device=xyz.device)
        feature = torch.cat([xyz, time_fea], dim=-1)
        feature = self.encoder(feature.detach(), bound=self.bound, max_level=self.max_level)
        output = self.feature_net(feature)
        # return output[:, :3], output[:, 3:]
        return None, output


class shs_predictor(nn.Module):
    def __init__(self, parameters):
        super().__init__()
        self.bound = parameters['bound'] if 'bound' in parameters.keys() else 2
        self.max_level = 16

        self.encoder_dict = {}
        self.encoder = TCNN_hashgrid(num_levels=16, level_dim=2, log2_hashmap_size=19, base_resolution=16,
                                     desired_resolution=2048 * self.bound, interpolation='linear')
        self.pos_in_dim = self.encoder.output_dim
        self.sh_net = MLP(self.pos_in_dim, 16*3, [128, 128], 3, bias=False, activation='relu')

    def forward(self, xyz, time_fea):
        time_fea = torch.full((xyz.shape[0], 1), time_fea, device=xyz.device)
        feature = torch.cat([xyz, time_fea], dim=-1)
        # feature = self.encoder_dict[idx](feature, bound=self.bound, max_level=self.max_level)
        feature = self.encoder(feature, bound=self.bound, max_level=self.max_level)
        sh_delta = self.sh_net(feature)
        return sh_delta


class shs_predictor2(nn.Module):
    def __init__(self, parameters):
        super().__init__()
        self.bound = parameters['bound'] if 'bound' in parameters.keys() else 2
        self.max_level = 16

        self.encoder_dict = {}
        self.encoder = TCNN_hashgrid(num_levels=16, level_dim=2, log2_hashmap_size=19, base_resolution=16,
                                     desired_resolution=2048 * self.bound, interpolation='linear')
        self.pos_in_dim = self.encoder.output_dim
        self.sh_net = MLP(self.pos_in_dim, 1, [128, 128], 3, bias=False, activation='relu')

    def forward(self, xyz, time_fea):
        time_fea = torch.full((xyz.shape[0], 1), time_fea, device=xyz.device)
        feature = torch.cat([xyz, time_fea], dim=-1)
        # feature = self.encoder_dict[idx](feature, bound=self.bound, max_level=self.max_level)
        feature = self.encoder(feature, bound=self.bound, max_level=self.max_level)
        sh_delta = self.sh_net(feature)
        return sh_delta


class GaussianPrediction(nn.Module):
    def __init__(self):
        super().__init__()
        self.pos_in_dim = 60 + 9 + 20
        self.pos_net = MLP(self.pos_in_dim, 7, [256 for _ in range(3)], 4, bias=False, activation='relu')
        self.opacity_net = MLP(self.pos_in_dim, 1, [128 for _ in range(3)], 4, bias=False, activation='relu')

    def forward(self, xyz, time_fea, timestamp):
        xyz = positional_encoding(xyz, 10)  # 3 * 2 * L
        timestamp = torch.full((xyz.shape[0], 1), timestamp, device=xyz.device)
        timestamp = positional_encoding(timestamp, 10)  # 1 * 2 * L
        time_fea = torch.cat((xyz, time_fea, timestamp), dim=-1)  # 60 + 9 + 20
        pos_rot_delta = self.pos_net(time_fea)
        opa_delta = self.opacity_net(time_fea)

        return pos_rot_delta, opa_delta


class GaussianHexPlane(nn.Module):
    def __init__(self, params):
        super().__init__()

        args = AttrDict({
            'net_width': 128,
            'timebase_pe': 4,
            'defor_depth': 0,
            'posebase_pe': 10,
            'scale_rotation_pe': 2,
            'opacity_pe': 2,
            'timenet_width': 64,
            'timenet_output': 32,
            'bounds': 1.6,
            'kplanes_config': {
                 'grid_dimensions': 2,
                 'input_coordinate_dim': 4,
                 'output_coordinate_dim': 16,
                 'resolution': [128, 128, 128, 300]  # [64, 64, 64, 150]
            },
            'multires': [1, 2],
            'no_dx': params['static_position'],
            'no_grid': False,
            'no_ds': params['static_scale'],
            'no_dr': params['static_rotation'],
            'no_do': params['static_opacity'],  # True in coarse, False in Refine
            'no_dshs': params['static_color'],
            'empty_voxel': False,
            'grid_pe': 0,
            'render_process': False,
            'static_mlp': False,
            'apply_rotation': False
        })
        self.deformation = deform_network(args)

    def forward(self, point, scales=None, rotations=None, opacity=None, shs=None, times_sel=None):
        return self.deformation(point, scales, rotations, opacity, shs, times_sel)


class KPlane(nn.Module):
    def __init__(self):
        super().__init__()

        args = AttrDict({
            'net_width': 128,
            'timebase_pe': 4,
            'defor_depth': 0,
            'posebase_pe': 10,
            'scale_rotation_pe': 2,
            'opacity_pe': 2,
            'timenet_width': 64,
            'timenet_output': 32,
            'bounds': 1.6,
            'kplanes_config': {
                 'grid_dimensions': 2,
                 'input_coordinate_dim': 3,
                 'output_coordinate_dim': 30,
                 'resolution': [160, 160, 160,]
            },
            'multires': [1,],
            'no_grid': False,
            'no_dx': True,
            'empty_voxel': False,
            'grid_pe': 0,
            'render_process': False,
            'static_mlp': False,
            'apply_rotation': False
        })
        from edgegaussian_utils.kplane_deformation import deform_network
        self.deformation = deform_network(args)

    def forward(self, point, rays, times_sel=None, shading=None):
        pos, color, dx = self.deformation(point, times_sel)
        color = torch.sigmoid(color)
        return color.clamp(0., 1.), None


def getcolormodel(rgbfuntion, params=None):
    if params is None:
        params = dict()

    if rgbfuntion == "sandwich":
        rgbdecoder = Sandwich(12, 3)
    elif rgbfuntion == "sandwich12":
        rgbdecoder = Sandwich(15, 3)
    elif rgbfuntion == "sandwichnoact":
        rgbdecoder = Sandwichnoact(9, 3)
    elif rgbfuntion == 'rgbwitho':
        rgbdecoder = RGBwithO(9, 3)
    elif rgbfuntion == 'ingpt':  # have the best performance but very slow
        params['albedo-hidden'] = [64, 64]
        params['albedo-layers'] = 3
        params['specular-hidden'] = [32]
        rgbdecoder = ingp(params)
    elif rgbfuntion == 'ingpmiddle':
        params['albedo-hidden'] = [64, 32]
        params['albedo-layers'] = 3
        params['specular-hidden'] = [32]
        rgbdecoder = ingp(params)
    elif rgbfuntion == 'ingpmiddle-2':
        params['albedo-hidden'] = [64, 64]
        params['albedo-layers'] = 3
        params['specular-hidden'] = [16]
        rgbdecoder = ingp(params)
    elif rgbfuntion == 'ingpsmall':
        params['albedo-hidden'] = [32]
        params['albedo-layers'] = 2
        params['specular-hidden'] = [16]
        rgbdecoder = ingp(params)
    elif rgbfuntion == 'ingptiny':
        params['albedo-hidden'] = [16]
        params['albedo-layers'] = 2
        params['specular-hidden'] = [8]
        rgbdecoder = ingp(params)
    elif rgbfuntion == 'mlp':
        params['albedo-hidden'] = [128, 128]
        params['albedo-layers'] = 3
        params['specular-hidden'] = [32]
        params['mlponly'] = True
        rgbdecoder = ingp(params)
    elif rgbfuntion == 'moving':
        params['albedo-hidden'] = [32]
        params['albedo-layers'] = 2
        params['specular-hidden'] = [16]
        rgbdecoder = pred_pos_color(params)
    elif rgbfuntion == 'moving-color':
        params['albedo-hidden'] = [32]
        params['albedo-layers'] = 2
        params['specular-hidden'] = [16]
        rgbdecoder = pred_pos_color_co(params)
    elif rgbfuntion == 'deformation':
        params['hidden'] = [64, 128, 64]
        params['layers'] = 4
        params['output'] = 3
        rgbdecoder = pred_pos(params)
    elif rgbfuntion == 'deformation2':
        rgbdecoder = pred_pos_6(params)
    elif rgbfuntion == 'deformation3':
        params['hidden'] = [64, 64]
        params['layers'] = 3
        params['output'] = 3
        rgbdecoder = pred_pos_static(params)
    elif rgbfuntion == 'control':
        rgbdecoder = control_net(params)
    elif rgbfuntion == 'deformationgs':
        params['hidden'] = [64, 64]
        params['hidden2'] = [128, 128]
        params['layers'] = 3
        rgbdecoder = pred_gaussian(params)
    elif rgbfuntion == 'deformationgp':  # GaussianPrediction
        rgbdecoder = GaussianPrediction()
    elif rgbfuntion == 'deformationhex':  # 4DGaussians
        # static_opa = params['static_opacity']
        rgbdecoder = GaussianHexPlane(params)
    elif rgbfuntion == 'shs':
        rgbdecoder = shs_predictor(params)
    elif rgbfuntion == 'shs2':
        rgbdecoder = shs_predictor2(params)
    elif rgbfuntion == 'nerf2mesh':
        params['albedo-hidden'] = [64, 64]
        params['albedo-layers'] = 3
        params['specular-hidden'] = [16]
        rgbdecoder = nerfTomesh(params)
    elif rgbfuntion == 'sg':
        params['albedo-hidden'] = [64]
        params['albedo-layers'] = 2
        params['specular-hidden'] = [64]
        rgbdecoder = SphericalGaussian(params)
    elif rgbfuntion == 'tsg':
        params['albedo-hidden'] = [64]
        params['albedo-layers'] = 2
        params['specular-hidden'] = [64]
        rgbdecoder = TimeInstantSphericalGaussian(params)
    elif rgbfuntion == 'hsg':
        rgbdecoder = HexPlaneSphericalGaussian(params)
    elif rgbfuntion == 'kplane':
        rgbdecoder = KPlane()
    elif rgbfuntion == 'texnet':
        params['specular-hidden'] = [16]
        rgbdecoder = Texture_Net(params)
    else:
        print("rgbfunction not found!")
        return None
    return rgbdecoder


def interpolate_point(pcd, N=4):

    oldxyz = pcd.points
    oldcolor = pcd.colors
    oldnormal = pcd.normals
    oldtime = pcd.times

    timestamps = np.unique(oldtime)

    newxyz = []
    newcolor = []
    newnormal = []
    newtime = []
    for timeidx, time in enumerate(timestamps):
        selectedmask = oldtime == time
        selectedmask = selectedmask.squeeze(1)

        if timeidx == 0:
            newxyz.append(oldxyz[selectedmask])
            newcolor.append(oldcolor[selectedmask])
            newnormal.append(oldnormal[selectedmask])
            newtime.append(oldtime[selectedmask])
        else:
            xyzinput = oldxyz[selectedmask]
            xyzinput = torch.from_numpy(xyzinput).float().cuda()
            xyzinput = xyzinput.unsqueeze(0).contiguous()  # 1 x N x 3
            xyznnpoints = knn(2, xyzinput, xyzinput, False)

            nearestneibourindx = xyznnpoints[0, 1].long()  # N x 1
            spatialdistance = torch.norm(xyzinput - xyzinput[:, nearestneibourindx, :], dim=2)  #  1 x N
            spatialdistance = spatialdistance.squeeze(0)

            diff_sorted, _ = torch.sort(spatialdistance)
            N = spatialdistance.shape[0]
            num_take = int(N * 0.25)
            masks = spatialdistance > diff_sorted[-num_take]
            masksnumpy = masks.cpu().numpy()

            newxyz.append(oldxyz[selectedmask][masksnumpy])
            newcolor.append(oldcolor[selectedmask][masksnumpy])
            newnormal.append(oldnormal[selectedmask][masksnumpy])
            newtime.append(oldtime[selectedmask][masksnumpy])
            #
    newxyz = np.concatenate(newxyz, axis=0)
    newcolor = np.concatenate(newcolor, axis=0)
    newtime = np.concatenate(newtime, axis=0)
    assert newxyz.shape[0] == newcolor.shape[0]

    newpcd = BasicPointCloud(points=newxyz, colors=newcolor, normals=None, times=newtime)

    return newpcd


def interpolate_pointv3(pcd, N=4, m=0.25):

    oldxyz = pcd.points
    oldcolor = pcd.colors
    oldnormal = pcd.normals
    oldtime = pcd.times

    timestamps = np.unique(oldtime)

    newxyz = []
    newcolor = []
    newnormal = []
    newtime = []
    for timeidx, time in enumerate(timestamps):
        selectedmask = oldtime == time
        selectedmask = selectedmask.squeeze(1)

        if timeidx % N == 0:
            newxyz.append(oldxyz[selectedmask])
            newcolor.append(oldcolor[selectedmask])
            newnormal.append(oldnormal[selectedmask])
            newtime.append(oldtime[selectedmask])

        else:
            xyzinput = oldxyz[selectedmask]
            xyzinput = torch.from_numpy(xyzinput).float().cuda()
            xyzinput = xyzinput.unsqueeze(0).contiguous()  # 1 x N x 3
            xyznnpoints = knn(2, xyzinput, xyzinput, False)

            nearestneibourindx = xyznnpoints[0, 1].long()  # N x 1  skip the first one, we select the second closest one
            spatialdistance = torch.norm(xyzinput - xyzinput[:, nearestneibourindx, :], dim=2)  #  1 x N
            spatialdistance = spatialdistance.squeeze(0)

            diff_sorted, _ = torch.sort(spatialdistance)
            M = spatialdistance.shape[0]
            num_take = int(M * m)
            masks = spatialdistance > diff_sorted[-num_take]
            masksnumpy = masks.cpu().numpy()

            newxyz.append(oldxyz[selectedmask][masksnumpy])
            newcolor.append(oldcolor[selectedmask][masksnumpy])
            newnormal.append(oldnormal[selectedmask][masksnumpy])
            newtime.append(oldtime[selectedmask][masksnumpy])
            #
    newxyz = np.concatenate(newxyz, axis=0)
    newcolor = np.concatenate(newcolor, axis=0)
    newtime = np.concatenate(newtime, axis=0)
    assert newxyz.shape[0] == newcolor.shape[0]

    newpcd = BasicPointCloud(points=newxyz, colors=newcolor, normals=None, times=newtime)

    return newpcd


def interpolate_partuse(pcd, N=4):
    # used in ablation study
    oldxyz = pcd.points
    oldcolor = pcd.colors
    oldnormal = pcd.normals
    oldtime = pcd.times

    timestamps = np.unique(oldtime)

    newxyz = []
    newcolor = []
    newnormal = []
    newtime = []
    for timeidx, time in enumerate(timestamps):
        selectedmask = oldtime == time
        selectedmask = selectedmask.squeeze(1)

        if timeidx % N == 0:
            newxyz.append(oldxyz[selectedmask])
            newcolor.append(oldcolor[selectedmask])
            newnormal.append(oldnormal[selectedmask])
            newtime.append(oldtime[selectedmask])

        else:
            pass
            #
    newxyz = np.concatenate(newxyz, axis=0)
    newcolor = np.concatenate(newcolor, axis=0)
    newtime = np.concatenate(newtime, axis=0)
    assert newxyz.shape[0] == newcolor.shape[0]

    newpcd = BasicPointCloud(points=newxyz, colors=newcolor, normals=None, times=newtime)

    return newpcd


def padding_point(pcd, N=4):

    oldxyz = pcd.points
    oldcolor = pcd.colors
    oldnormal = pcd.normals
    oldtime = pcd.times

    timestamps = np.unique(oldtime)
    totallength = len(timestamps)

    newxyz = []
    newcolor = []
    newnormal = []
    newtime = []
    for timeidx, time in enumerate(timestamps):
        selectedmask = oldtime == time
        selectedmask = selectedmask.squeeze(1)

        if timeidx != 0 and timeidx != len(timestamps) - 1:
            newxyz.append(oldxyz[selectedmask])
            newcolor.append(oldcolor[selectedmask])
            newnormal.append(oldnormal[selectedmask])
            newtime.append(oldtime[selectedmask])

        else:
            newxyz.append(oldxyz[selectedmask])
            newcolor.append(oldcolor[selectedmask])
            newnormal.append(oldnormal[selectedmask])
            newtime.append(oldtime[selectedmask])

            xyzinput = oldxyz[selectedmask]
            xyzinput = torch.from_numpy(xyzinput).float().cuda()
            xyzinput = xyzinput.unsqueeze(0).contiguous()  # 1 x N x 3

            xyznnpoints = knn(2, xyzinput, xyzinput, False)

            nearestneibourindx = xyznnpoints[0, 1].long()  # N x 1  skip the first one, we select the second closest one
            spatialdistance = torch.norm(xyzinput - xyzinput[:, nearestneibourindx, :], dim=2)  #  1 x N
            spatialdistance = spatialdistance.squeeze(0)

            diff_sorted, _ = torch.sort(spatialdistance)
            N = spatialdistance.shape[0]
            num_take = int(N * 0.125)
            masks = spatialdistance > diff_sorted[-num_take]
            masksnumpy = masks.cpu().numpy()

            newxyz.append(oldxyz[selectedmask][masksnumpy])
            newcolor.append(oldcolor[selectedmask][masksnumpy])
            newnormal.append(oldnormal[selectedmask][masksnumpy])

            if timeidx == 0:
                newtime.append(oldtime[selectedmask][masksnumpy] - (1 / totallength))
            else:
                newtime.append(oldtime[selectedmask][masksnumpy] + (1 / totallength))
    newxyz = np.concatenate(newxyz, axis=0)
    newcolor = np.concatenate(newcolor, axis=0)
    newtime = np.concatenate(newtime, axis=0)
    assert newxyz.shape[0] == newcolor.shape[0]

    newpcd = BasicPointCloud(points=newxyz, colors=newcolor, normals=None, times=newtime)

    return newpcd


def pix2ndc(v, S):
    return (v * 2.0 + 1.0) / S - 1.0


def ndc2pix(v, S):
    return ((v + 1.0) * S - 1.0) * 0.5
