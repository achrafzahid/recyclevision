from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import numpy as np
import torch
from torch import nn
from train_sam_decoder import logit_target, training_step, augmented_box

class DummyPrompt:
    def __call__(self,points,boxes,masks):return torch.zeros((1,2,4)),torch.zeros((1,4,4,4))
    def get_dense_pe(self):return torch.zeros((1,4,4,4))

class DummyDecoder(nn.Module):
    def __init__(self):
        super().__init__();self.v=nn.Parameter(torch.tensor(0.3))
    def forward(self,**kwargs):
        return self.v.expand(1,1,256,256),self.v.expand(1,1)

class DummyEncoder:
    img_size=1024

class DummySam:
    def __init__(self):
        self.prompt_encoder=DummyPrompt();self.mask_decoder=DummyDecoder()
        self.image_encoder=DummyEncoder();self.device=torch.device('cpu');self.mask_threshold=0.

class IdentityTransform:
    def apply_boxes(self,boxes,size):return boxes

class DummyPredictor:
    def __init__(self,sam):
        self.original_size=(160,200);self.input_size=(160,200)
        self.transform=IdentityTransform();self.features=torch.zeros((1,4,4,4))
        self.model=sam


def test_target_padding_and_shape():
    sam=DummySam();predictor=DummyPredictor(sam)
    gt=np.ones((160,200),dtype=np.uint8)
    target=logit_target(gt,predictor,(256,256),'cpu')
    assert target.shape==(1,1,256,256)
    assert float(target[0,0,0,0])==1.
    assert float(target[0,0,255,255])==0.


def test_training_step_modifies_mask_decoder_only():
    sam=DummySam();predictor=DummyPredictor(sam)
    opt=torch.optim.AdamW(sam.mask_decoder.parameters(),lr=.05)
    gt=np.zeros((160,200),dtype=np.uint8);gt[10:90,20:120]=1
    old=sam.mask_decoder.v.item()
    loss=training_step(sam,predictor,np.array([20,10,120,90],np.float32),gt,opt)
    assert loss>0
    assert sam.mask_decoder.v.item()!=old


def test_jitter_zero_is_identity():
    import random
    box=np.array([10,20,100,90],np.float32)
    result=augmented_box(box,200,200,0,random.Random(42))
    assert np.array_equal(box,result)
