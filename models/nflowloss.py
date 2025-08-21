import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint
import math
from torch import Tensor
from typing import List, Tuple
import torch.nn.functional as F

class NFlowLoss(nn.Module):
    """Diffusion Loss"""
    def __init__(self, target_channels, z_channels, depth, width, num_sampling_steps, grad_checkpointing=False):
        super().__init__()
        self.in_channels = target_channels
        if target_channels == 16:
            self.net = MaskConditionalBlock(
                target_channels,
                z_channels,
                1,
                num_layer=6,
                maskparams=(
                    (8, 2, 0),
                    (8, 2, 1),  
                    (4, 2, 0), 
                    (2, 2, 1), 
                    (1, 2, 0), 
                    (1, 2, 1))
                    )
        

    @torch.compile
    def forward(self, target, z, mask=None):
        noise, scale, allxsq, allscale = self.net.forward(target, z)
        
        allscale = allscale.cumsum(dim=0)
        
        loss = math.log(2*math.pi) + allxsq -  2 * allscale
        loss = loss.mean(dim=0)
        lastxsq = allxsq
        lastscale = allscale
        if mask is not None:
            loss = (loss * mask).sum() / mask.sum()
            lastxsq = (lastxsq * mask).sum(dim=-1) / mask.sum(dim=-1)
            lastscale = (lastscale * mask).sum(dim=-1) / mask.sum(dim=-1)
        else:
            lastxsq = lastxsq.mean(dim=-1)
            lastscale = lastscale.mean(dim=-1)
        
        return loss.mean(), lastxsq, lastscale

    def sample(self, z, temperature=1.0, cfg=1.0):
        assert cfg == 1.0
        noise = torch.randn((z.shape[0], self.in_channels), dtype=z.dtype, device=z.device)
        latent, scale = self.net.reverse(noise, z)
        #renoise = self.net.forward(latent, z)[0]
        #print("genmain", noise - renoise, scale.mean())
        return latent


def PartialMask(size: int, patch_size: int, period: int=2, offset: int=0):
    '''
    ret (size,) bool
    '''
    if patch_size < 0:
        idx: Tensor = torch.randperm(size)
        mask = (idx % period != offset) # offset part is not updated but for condition
        return mask
    else:
        idx: Tensor = torch.arange(size)
        idx = idx // patch_size
        mask = (idx % period != offset) # offset part is not updated but for condition
        return mask

class Permutor(nn.Module):
    def __init__(self, halfdim, hiddim, ind):
        super().__init__()
        self.ind = nn.Parameter(ind, requires_grad=False)
        self.halfdim = halfdim
        self.hiddim = hiddim
        invind = torch.zeros_like(ind)
        invind[ind] = torch.arange(ind.shape[0], dtype=ind.dtype, device=ind.device)
        self.invind = nn.Parameter(invind, requires_grad=False)
    
    def forward(self, x: Tensor):
        '''
        x (B, d)
        '''
        x = x[:, self.ind]
        return x
    
    def reverse(self, x: Tensor):
        x = x[:, self.invind]
        return x

class MaskConditionalBlock(nn.Module):
    def __init__(self, 
                 hiddim: int, 
                 condition_dim: int, 
                 midratio: int, 
                 num_layer: int=12, 
                 maskparams: List[Tuple[int, int, int]]=(
                     (384, 2, 0), 
                     (192, 2, 0), 
                     (96, 2, 0), 
                     (48, 2, 0), 
                     (24, 2, 0), 
                     (12, 2, 0), 
                     (6, 2, 0), 
                     (3, 2, 0),
                     (1, 2, 0),
                     (384, 2, 1),
                     (-1, 2, 0),
                     (-1, 2, 0),
                     (-1, 2, 0),
                     (-1, 2, 0))):
        super().__init__()
        midratio = int(midratio)
        middim = condition_dim+midratio*hiddim
        middim2 = int(max(midratio, 8))*hiddim
        halfdim = hiddim // 2

        assert len(maskparams) == num_layer

        self.perms = nn.ModuleList()
        for ps1, per, offset in maskparams:
            mask = PartialMask(hiddim, ps1, per, offset).flatten()
            ind = torch.concat((torch.nonzero(mask).flatten(), torch.nonzero(mask.logical_not()).flatten()), dim=0)
            self.perms.append(Permutor(halfdim, hiddim, ind))

        self.num_layer = num_layer
        self.halfdim = halfdim
        self.prehalfproj1 = nn.ModuleList([nn.Sequential(nn.Linear(hiddim - halfdim, middim), nn.LayerNorm(middim)) for _ in range(num_layer)])
        self.prehalfproj2 = nn.ModuleList([nn.Sequential(nn.Linear(condition_dim, middim), nn.LayerNorm(middim)) for _ in range(num_layer)])
        self.halfproj = nn.ModuleList([nn.Sequential(
            nn.SiLU(inplace=True), 
            nn.Linear(middim, 2 * halfdim)) for _ in range(num_layer)]) # use ViT Instead?
        
        
        for i in range(num_layer):
            nn.init.zeros_(self.halfproj[i][-1].weight)
            nn.init.zeros_(self.halfproj[i][-1].bias)
        
        self.hiddim = hiddim

    def niceforward(self, x: Tensor, condition: Tensor):
        '''
        x (B, d)
        condition (B, d')
        '''
        B = condition.shape[0]
        scales = 0
        midx = []
        mids = []
        for i in range(self.num_layer):
            x = self.perms[i].forward(x)
            x1, x2 = x[:, :self.halfdim], x[:, self.halfdim:]
            if self.training:
                tau = 0.1 * torch.rand_like(condition[:, [0]])
                inx2 = torch.sqrt(1-tau) * x2 + torch.sqrt(tau) * torch.randn_like(x2)
            else:
                inx2 = x2
            so = self.halfproj[i](self.prehalfproj1[i](inx2)+self.prehalfproj2[i](condition))
            scale, offset = so.chunk(2, -1)
            x1 = (x1 - offset) * torch.exp(scale)
            x = torch.concat((x1, x2), dim=-1)

            scale = scale.mean(dim=-1) * (self.halfdim / self.hiddim)
            scales = scales + scale
            midx.append(x.square().mean(dim=-1))
            mids.append(scale)
        return x, scales, torch.stack(midx, dim=0), torch.stack(mids, dim=0)

    def nicereverse(self, x: Tensor, condition: Tensor):
        scales = 0
        for i in range(self.num_layer - 1, -1, -1):
            x1, x2 = x[:, :self.halfdim], x[:, self.halfdim:]
            so = self.halfproj[i](self.prehalfproj1[i](x2)+self.prehalfproj2[i](condition))
            scale, offset = so.chunk(2, -1)
            x1 = torch.exp(-scale) * x1 + offset
            x = torch.concat((x1, x2), dim=-1)
            x = self.perms[i].reverse(x)

            scale = scale.mean() * (self.halfdim / self.hiddim)
            scales = scales + scale
        return x, scales

    # @torch.compile
    def forward(self, x: Tensor, condition: Tensor):
        '''
        x (B, L, d)
        condition (B, L, d')
        '''
        x, scale, allxsq, allscale = self.niceforward(x, condition)
        return x, scale, allxsq, allscale

    # @torch.compile
    def reverse(self, x: Tensor, condition: Tensor):
        x, scale = self.nicereverse(x, condition)
        return x, scale

