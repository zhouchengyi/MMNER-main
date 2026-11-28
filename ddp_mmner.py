# -*- encoding: utf-8 -*-
'''
@File     : ddp_mner.py
@DateTime : 2025/08/31 00:06:36
@Author   : Swift
@Desc     : reset twitter2015 model
'''
# F9TSIK69TFXD
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models
from torchvision import transforms
from transformers import BertTokenizer
from transformers import BertModel
from torchcrf import CRF
from PIL import Image
import logging
import os
import glob
import numpy as np
import time
import random
import argparse
from tqdm import tqdm
import warnings
from transformers import AutoTokenizer
from utils.logger import obtain_logger,get_local_time
from model.utils import *
from metric import evaluate_pred_file
from config import tag2idx, idx2tag, max_len, max_node, log_fre
from utils.CrossAttention import DisCrossAttention, CrossAttention
import torch.nn.functional as F

warnings.filterwarnings("ignore")
predict_file = "./output/twitter2015/epoch_{}.txt"
device = torch.device("cuda:0")
model_path = "/home/ryy/model/MMNER-main/bert-base-uncased"



def seed_torch(seed=2021):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True


class MMNerDataset(Dataset):
    def __init__(self, textdir, imgdir="./data/twitter2015/image", imgdiff="./data/twitter2015/image_diff"):
        self.X_files = sorted(glob.glob(os.path.join(textdir, "*_s.txt")))
        self.Y_files = sorted(glob.glob(os.path.join(textdir, "*_l.txt")))
        self.P_files = sorted(glob.glob(os.path.join(textdir, "*_p.txt")))
        self._imgdir = imgdir
        self._imgdiff = imgdiff

        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)

    def __len__(self):
        return len(self.X_files)

    # def construct_inter_matrix(self, word_num, pic_num=max_node):
    #     mat = np.zeros((max_len, pic_num), dtype=np.float32)
    #     mat[:word_num, :pic_num] = 1.0
    #     return mat
    

    def construct_inter_matrix(self, word_num ,label_ids, pic_num=max_node ):
    
        # 初始化全零矩阵
        mat = np.zeros((max_len, pic_num), dtype=np.float32)

        # 允许与图像交互的 NER 标签（实体类）
        valid_tags = {1, 2, 3, 4, 5, 6, 7, 8}  # 只允许 B-PER, I-PER, B-LOC, I-LOC, B-ORG, I-ORG, B-OTHER, I-OTHER

        # 只有 NER 实体 Token 允许交互
        for i in range(word_num):
            if label_ids[i] in valid_tags:  
                mat[i, :pic_num] = 1.0  # 允许当前 Token 关注所有相关图片

        return mat


    def __getitem__(self, idx):
        with open(self.X_files[idx], "r", encoding="utf-8") as fr:
            s = fr.readline().split("\t")

        with open(self.Y_files[idx], "r", encoding="utf-8") as fr:
            l = fr.readline().split("\t")

        with open(self.P_files[idx], "r", encoding="utf-8") as fr:
            imgid = fr.readline()
            picpaths = [os.path.join(self._imgdir, "{}/{}_{}.jpg".format(imgid, entity, imgid))
                        for entity in ["crop_person", "crop_miscellaneous", "crop_location", "crop_organization"]]
            # pic_diff_paths = [os.path.join(self._imgdiff, "{}/{}_{}.jpg".format(imgid, entity, imgid))
            #             for entity in ["crop_person", "crop_miscellaneous", "crop_location", "crop_organization"]]

        ntokens = ["[CLS]"]
        label_ids = [tag2idx["CLS"]]
        for word, label in zip(s, l):    # iterate every word
            tokens = self.tokenizer.tokenize(word)    # one word may be split into several tokens
            ntokens.extend(tokens)
            for i, _ in enumerate(tokens):
                label_ids.append(tag2idx[label] if i == 0 else tag2idx["X"])
        ntokens = ntokens[:max_len-1]
        ntokens.append("[SEP]")
        label_ids = label_ids[:max_len-1]
        label_ids.append(tag2idx["SEP"])

        matrix = self.construct_inter_matrix(len(label_ids), label_ids, len(picpaths))

        input_ids = self.tokenizer.convert_tokens_to_ids(ntokens)
        mask = [1] * len(input_ids)
        segment_ids = [0] * max_len

        pad_len = max_len - len(input_ids)
        rest_pad = [0] * pad_len    # pad to max_len
        input_ids.extend(rest_pad)
        mask.extend(rest_pad)
        label_ids.extend(rest_pad)

        # pad ntokens
        ntokens.extend(["pad"] * pad_len)

        return {
            "ntokens": ntokens,
            "input_ids": input_ids,
            "segment_ids": segment_ids,
            "mask": mask,
            "label_ids": label_ids,
            "picpaths": picpaths,
            # "pic_diff_paths": pic_diff_paths,
            "matrix": matrix
        }


# 并用 collate_fn 处理成批量
def collate_fn(batch):
    input_ids = []
    token_type_ids = []
    attention_mask = []
    label_ids = []

    b_ntokens = []
    b_matrix = []
    b_img = torch.zeros(len(batch)*max_node, 3, 224, 224)
    g_img = torch.zeros(len(batch)*max_node, 3, 224, 224)

    preprocess = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])])

    for idx, example in enumerate(batch):
        b_ntokens.append(example["ntokens"])
        input_ids.append(example["input_ids"])
        token_type_ids.append(example["segment_ids"])
        attention_mask.append(example["mask"])
        label_ids.append(example["label_ids"])
        b_matrix.append(example["matrix"])

        for i, picpath in enumerate(example["picpaths"]):
            try:
                b_img[idx*max_node+i] = preprocess(Image.open(picpath).convert('RGB'))
            except:
                print("========={} error!===============".format(picpath))
                exit(1)
        
        # for i, pic_diff_path in enumerate(example["pic_diff_paths"]):
        #     try:
        #         g_img[idx*max_node+i] = preprocess(Image.open(pic_diff_path).convert('RGB'))
        #     except:
        #         print("========={} error!===============".format(pic_diff_path))
        #         exit(1)
            

    return {
        "b_ntokens": b_ntokens,
        "x": {
            "input_ids": torch.tensor(input_ids).to(device),
            "token_type_ids": torch.tensor(token_type_ids).to(device),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.uint8).to(device)
        },
        "b_img": torch.tensor(b_img).to(device),
        # "g_img": torch.tensor(g_img).to(device),
        "b_matrix": torch.tensor(b_matrix).to(device),
        "y": torch.tensor(label_ids).to(device)
    }

    
class MMNerModel(nn.Module):

    def __init__(self, d_model=512, d_hidden=256, n_heads=8, dropout=0.4, layer=6, tag2idx=tag2idx):
        super(MMNerModel, self).__init__()

        self.bert = BertModel.from_pretrained("./bert-base-uncased")
        self.resnet = models.resnet152(pretrained=True)
        self.crf = CRF(len(tag2idx), batch_first=True)
        # self.hidden2tag = nn.Linear(2*d_model, len(tag2idx))
        self.hidden2tag = nn.Linear(768 + 512, len(tag2idx))
        self.hidden3tag = nn.Linear(512 * 2, len(tag2idx))
        objcnndim = 2048
        fc_feats = self.resnet.fc.in_features
        self.resnet.fc = nn.Linear(in_features=fc_feats, out_features=objcnndim, bias=True)

        self.layer = layer
        self.dp = dropout
        self.d_model = d_model
        self.hid = d_hidden
        # self.prototypes_8 = torch.nn.Parameter(torch.randn(8, 4, 512).to("cuda"))
        # self.prototypes_9 = torch.nn.Parameter(torch.randn(9, 4, 512).to("cuda"))
        # self.prototypes_16 = torch.nn.Parameter(torch.randn(16, 4, 512).to("cuda"))
        self.prototypes_8 = None
        self.prototypes_9 = None
        self.prototypes_16 = None
        # nn.init.xavier_uniform_(self.prototypes_8)
        # nn.init.xavier_uniform_(self.prototypes_16)
        # nn.init.xavier_uniform_(self.prototypes_9)

        self.trans_txt = nn.Linear(768, d_model)
        self.trans_obj = nn.Sequential(Linear(objcnndim, d_model), nn.ReLU(), nn.Dropout(dropout), Linear(d_model, d_model), nn.ReLU(), nn.Dropout(dropout))

        # text
        self.mhatt_x = clone(MultiHeadedAttention(n_heads, d_model, dropout), layer)
        self.ffn_x = clone(PositionwiseFeedForward(d_model, d_hidden), layer)
        self.res4ffn_x = clone(SublayerConnectionv2(d_model, dropout), layer)
        self.res4mes_x = clone(SublayerConnectionv2(d_model, dropout), layer)

        # img
        self.mhatt_o = clone(MultiHeadedAttention(n_heads, d_model, dropout, v=0, output=0), layer)
        self.ffn_o = clone(PositionwiseFeedForward(d_model, d_hidden), layer)
        self.res4mes_o = clone(SublayerConnectionv2(d_model, dropout), layer)
        self.res4ffn_o = clone(SublayerConnectionv2(d_model, dropout), layer)

        self.mhatt_x2o = clone(Linear(d_model * 2, d_model), layer)
        self.mhatt_o2x = clone(Linear(d_model * 2, d_model), layer)
        self.xgate = clone(SublayerConnectionv2(d_model, dropout), layer)
        self.ogate = clone(SublayerConnectionv2(d_model, dropout), layer)

        # 解耦
        embed_dim = 512
        self.t_dis = DisCrossAttention(embed_dim)
        self.v_dis = DisCrossAttention(embed_dim)
        self.bert_dis = DisCrossAttention(768)
        self.t_cross = CrossAttention(embed_dim)
        # self.v_cross = CrossAttention(embed_dim)

        # LFA
        latent_dim = 512
        self.proj1_t_high = nn.Linear(latent_dim, latent_dim)
        self.proj2_t_high = nn.Linear(latent_dim, latent_dim)
        self.proj1_v_high = nn.Linear(latent_dim, latent_dim)
        self.proj2_v_high = nn.Linear(latent_dim, latent_dim)

        self.proj1_v = nn.Linear(latent_dim * 1, latent_dim * 1)
        self.proj2_v = nn.Linear(latent_dim * 1, latent_dim)
        self.proj1_t = nn.Linear(latent_dim * 1, latent_dim * 1)
        self.proj2_t = nn.Linear(latent_dim * 1, latent_dim)
        
        self.lnner =  nn.Linear(latent_dim*2, latent_dim)
        self.gate = nn.Linear(latent_dim, 1)

        # new
        self.features = nn.Parameter(torch.rand(1, 512))
        nn.init.xavier_normal_(self.features)

    def featute_dis(self, t, v):

        t_star, t_ru, _ = self.t_dis(t)
        v_star, v_ru, _ = self.v_dis(v)
        t = t + 0.6 * t_ru  # 0.7975---0.1
        v = v + 0.6 * v_ru

        # t = t + 0.1 * t_ru + 0.1 * t_star
        # v = v + 0.1 * v_ru + 0.1 * v_star
        
        # tt_star, vv_star = torch.cat([t, t_star], dim=1), torch.cat([v, v_star], dim=1)
        # t = self.t_cross(tt_star, tt_star, tt_star)[:,:128,:]
        # v = self.v_cross(vv_star, vv_star, vv_star)[:,:4,:]

        return t, v

    def feature_enchance(self, t , v, m = True):

        t_t = self.t_cross(t, t, t) + t
        # v_v = self.v_cross(v, v, v) + v
        t_v = self.t_cross(t, v, v)
        # v_t = self.v_cross(v, t, t)
        
        if m:
            # v_t = self.proj2_v_high(F.dropout(F.relu(self.proj1_v_high(v_t)), p = 0.01)) + v
            t_v = self.proj2_t_high(F.dropout(F.relu(self.proj1_t_high(t_v)), p = 0.01)) + t
        else:
            # v_t = self.proj2_v_high(F.relu(self.proj1_v_high(v_t))) + v
            t_v = self.proj2_t_high(F.relu(self.proj1_t_high(t_v))) + t
        
        t_out = torch.mean(torch.stack([t_t, t_v], dim=1), dim=1)
        x = F.relu(self.proj1_t(t_out))
        # v_out = v_t
        # o = F.relu(self.proj1_v(v_out))
        o = None
        return x , o

    def compute_intent_prob(self, features, prototypes, mask):
        similarity = torch.matmul(features, prototypes)  # 计算相似度
        if mask:
            mask = mask.masked_fill(mask == 0, float('-inf')).unsqueeze(1)
            x_mask = mask.clone()
            x_mask[x_mask == 1] = 0
            similarity = similarity + mask
        intent_prob = F.softmax(similarity, dim=-1)  # Softmax 归一化
        return intent_prob


    # 条件对数似然  该函数计算序列标注的损失函数（负对数似然损失）
    # def log_likelihood(self, x, b_img, g_img, inter_matrix, text_mask, tags):
    def log_likelihood(self, x, b_img, inter_matrix, text_mask, tags):
        """
        inter_matrix: batch, max_len, 4
        text_mask: batch, max_len
        """
        # xn:句子最大长度  objn: 图像中的对象数量 (16,128,4)
        batch_size, xn, objn = inter_matrix.size(0), inter_matrix.size(1), inter_matrix.size(2)
        inter_matrix = inter_matrix.unsqueeze(-1)
        matrix4obj = torch.transpose(inter_matrix, 1, 2)
        crf_mask = x["attention_mask"]
        x = self.bert(**x)[0] # 文本特征 (16,128,768)
        o = self.resnet(b_img).view(batch_size, max_node, -1)
        # o_diff = self.resnet(g_img).view(batch_size, max_node, -1)
        o = self.trans_obj(o) # 视觉特征 (16, 4, 512) 
        # o_diff = self.trans_obj(o_diff)

        bert_x = x.clone()    # [8, 128, 768] 
        x = self.trans_txt(x)    # 将文本特征与视觉特征对齐 (8, 128, 512)
        x_org = x

        # 创新
        entity_matrix = torch.zeros((batch_size, 10), dtype=torch.long).to("cuda")
        inter = torch.nonzero(inter_matrix.squeeze(-1)[:,:,0].squeeze(-1) == 1) # N,m  batch 0-15 ，seq 0-127 
            
        for k in range(batch_size):
            tokens = inter[inter[:, 0] == k, 1]  # 选取 batch `i` 内的 token 索引
            if len(tokens) > 0: # 如果该 batch 里有实体，则填充最多4个
                entity_matrix[k, :min(len(tokens), 10)] = tokens[:10]  # 截取最多 4 个
                    
        batch_indices = torch.arange(batch_size).unsqueeze(1).expand(-1, 10).to("cuda")        
        entity_mask = (entity_matrix != 0).float().unsqueeze(-1)
        x_entity_features = x[batch_indices, entity_matrix, :] * entity_mask

        features = self.features.unsqueeze(0)  # (1, 1, 512)
        features = features.expand(batch_size, -1, -1)  # (batch_size, 1, 512)
        x_new = torch.cat([features, x_entity_features], dim=1)  # 结果是 (batch_size, 11, 512)
            
        mask = entity_matrix != 0
        x_mask = mask.int() # 转为0/1矩阵
        ones_column = torch.ones(x_mask.size(0), 1, dtype=x_mask.dtype).to("cuda") 
        x_mask = torch.cat([ones_column,x_mask], dim=1)  # (batch_size, num_entities + 1)
        prototypes = self.mhatt_x[0](x_new, x_new, x_new, x_mask.unsqueeze(1))[:,0,:].unsqueeze(-2)

        # self.prototypes_16 = o
        # prototypes = self.prototypes_16 # [16, 4, 512]

        x_prob = self.compute_intent_prob(prototypes, x_entity_features.transpose(-1,-2), entity_mask.squeeze(-1))
        o_prob = self.compute_intent_prob(prototypes, o.transpose(-1,-2), None)

        # x_prob = self.compute_intent_prob(x_entity_features, prototypes.transpose(-1,-2)) * entity_mask
        # o_prob = self.compute_intent_prob(o, prototypes.transpose(-1,-2))

        w_x, w_o = torch.matmul(x_prob, prototypes), torch.matmul(o_prob, prototypes)
                
        x[batch_indices[mask], entity_matrix[mask], :] = w_x[mask]
        alpha = 0.0
        beta = 1.0
        o = alpha * o + beta * w_o 
        

        # Transformer
        for i in range(self.layer):
            # Text self-attention: batch, max_len, dim  16,128,512
            # newx = self.res4mes_x[i](x, self.mhatt_x[i](x, x, x, text_mask.unsqueeze(1)))

            # Text to Image Gating
            newx_ep = x.unsqueeze(2).expand(batch_size, max_len, objn, x.size(-1)) # [16, 128, 4, 512]
            o_ep = o.unsqueeze(1).expand(batch_size, xn, objn, o.size(-1))
            # o_ep_diff = o_diff.unsqueeze(1).expand(batch_size, xn, objn, o.size(-1)) # [16, 128, 4, 512]
            o_all = o_ep

            # batch, xn, objn, dmodel
            x2o_gates = torch.sigmoid(self.mhatt_x2o[i](torch.cat((newx_ep, o_all), -1)))
            x2o = (x2o_gates * inter_matrix * o_all).sum(2)

            # Image to Text Gating
            x_ep = x.unsqueeze(1).expand(batch_size, objn, xn, x.size(-1))
            newo_ep = o.unsqueeze(2).expand(batch_size, objn, xn, o.size(-1))
            # B O T H
            o2x_gates = torch.sigmoid(self.mhatt_o2x[i](torch.cat((x_ep, newo_ep), -1)))
            o2x = (o2x_gates * matrix4obj * x_ep).sum(2)

            # 更新文本和图像特征
            newx = self.xgate[i](x, x2o)
            newo = self.ogate[i](o, o2x)

            # FNN
            x = self.res4ffn_x[i](newx, self.ffn_x[i](newx)) # [16, 128, 512]
            o = self.res4ffn_o[i](newo, self.ffn_o[i](newo))

        x = torch.cat((bert_x, x), dim=2) # [16, 128, 1024]
        x = self.hidden2tag(x) # [16, 128, 13]
        ner_loss = -self.crf(x, tags, mask=crf_mask)

        return ner_loss

    # def forward(self, x, b_img,g_img, inter_matrix, text_mask, tags, mode="val"):
    def forward(self, x, b_img, inter_matrix, text_mask, tags, mode="val"):
        """
        inter_matrix: batch, max_len, 4
        text_mask: batch, max_len
        """
        batch_size, xn, objn = inter_matrix.size(0), inter_matrix.size(1), inter_matrix.size(2)
        inter_matrix = inter_matrix.unsqueeze(-1)
        matrix4obj = torch.transpose(inter_matrix, 1, 2)
        crf_mask = x["attention_mask"]
        x = self.bert(**x)[0]
        o = self.resnet(b_img).view(batch_size, max_node, -1)
        # o_diff = self.resnet(g_img).view(batch_size, max_node, -1)
        o = self.trans_obj(o)
        # o_diff = self.trans_obj(o_diff)

        bert_x = x.clone()    
        x = self.trans_txt(x)
        
        for i in range(self.layer):
            # Text to Image Gating
            newx_ep = x.unsqueeze(2).expand(batch_size, max_len, objn, x.size(-1)) # [16, 128, 4, 512]
            o_ep = o.unsqueeze(1).expand(batch_size, xn, objn, o.size(-1))
            # o_ep_diff = o_diff.unsqueeze(1).expand(batch_size, xn, objn, o.size(-1)) # [16, 128, 4, 512]
            
            # batch, xn, objn, dmodel
            x2o_gates = torch.sigmoid(self.mhatt_x2o[i](torch.cat((newx_ep, o_ep), -1)))
           # 逐元素相乘，在第二个维度相加
            x2o = (x2o_gates * inter_matrix * o_ep).sum(2)

            # Image to Text Gating
            x_ep = x.unsqueeze(1).expand(batch_size, objn, xn, x.size(-1))
            newo_ep = o.unsqueeze(2).expand(batch_size, objn, xn, o.size(-1))
            # B O T H
            o2x_gates = torch.sigmoid(
                self.mhatt_o2x[i](torch.cat((x_ep, newo_ep), -1)))
            o2x = (o2x_gates * matrix4obj * x_ep).sum(2)

            newx = self.xgate[i](x, x2o)
            newo = self.ogate[i](o, o2x)

            x = self.res4ffn_x[i](newx, self.ffn_x[i](newx))
            o = self.res4ffn_o[i](newo, self.ffn_o[i](newo))

            # 创新
            entity_matrix = torch.zeros((batch_size, 4), dtype=torch.long).to("cuda")
            inter = torch.nonzero(inter_matrix.squeeze(-1)[:,:,0].squeeze(-1) == 1)
            
            for k in range(batch_size):
                tokens = inter[inter[:, 0] == k, 1]  # 选取 batch `i` 内的 token 索引
                if len(tokens) > 0: # 如果该 batch 里有实体，则填充最多4个
                    entity_matrix[k, :min(len(tokens), 4)] = tokens[:4]  # 截取最多 4 个
                    
            batch_indices = torch.arange(batch_size).unsqueeze(1).expand(-1, 4).to("cuda")        
            entity_mask = (entity_matrix != 0).float().unsqueeze(-1)
            x_entity_features = x[batch_indices, entity_matrix, :] * entity_mask 
            
            features = self.features.unsqueeze(0)  # (1, 1, 512)
            features = features.expand(batch_size, -1, -1)  # (batch_size, 1, 512)
            x_new = torch.cat([features, x_entity_features], dim=1)  # 结果是 (batch_size, 11, 512)

            # if batch_size == 8:
            #     self.prototypes_8 = o
            #     prototypes = self.prototypes_8
            # elif batch_size == 9:
            #     self.prototypes_9 = o
            #     prototypes = self.prototypes_9
            # else:
            #     self.prototypes_16 = o
            #     prototypes = self.prototypes_16

            mask = entity_matrix != 0
            x_mask = mask.int() # 转为0/1矩阵
            ones_column = torch.ones(x_mask.size(0), 1, dtype=x_mask.dtype).to("cuda") 
            x_mask = torch.cat([ones_column,x_mask], dim=1)  # (batch_size, num_entities + 1)
            prototypes = self.mhatt_x[i](x_new, x_new, x_new, x_mask.unsqueeze(1))[:,0,:].unsqueeze(-2)

            x_prob = self.compute_intent_prob(x_entity_features, prototypes.transpose(-1,-2)) * entity_mask
            o_prob = self.compute_intent_prob(o, prototypes.transpose(-1,-2)) 
            w_x, w_o = torch.matmul(x_prob, prototypes), torch.matmul(o_prob, prototypes)
                
            x[batch_indices[mask], entity_matrix[mask], :] = w_x[mask]
            alpha = 0.0
            beta = 1.0
            o = alpha * o + beta * w_o 

        x = torch.cat((bert_x, x), dim=2) 
        x = self.hidden2tag(x) 

        # 解码（Viterbi 解码），获取最优路径（预测标签）  输出：一个序列（预测的标签索引）
        return self.crf.decode(x, mask=crf_mask)


def save_model(model, model_path="./model.pt"):
    torch.save(model.state_dict(), model_path)
    print("Current Best mmner model has beed saved!")


def predict(epoch, model, dataloader, logger, mode="val", res=None):
    model.eval()
    with torch.no_grad():
        filepath = predict_file.format(mode, epoch)
        with open(filepath, "w", encoding="utf8") as fw:
            for i, batch in tqdm(enumerate(dataloader), total=len(dataloader), desc="Predicting"):
                b_ntokens = batch["b_ntokens"]
                x = batch["x"]
                b_img = batch["b_img"]
                # g_img = batch["g_img"]
                inter_matrix = batch["b_matrix"]
                text_mask = x["attention_mask"]
                y = batch["y"]
                # 预测的时候调用forward方法
                # output = model(x, b_img, g_img, inter_matrix, text_mask, y, mode)
                output = model(x, b_img, inter_matrix, text_mask, y, mode)

                # write into file
                for idx, pre_seq in enumerate(output):
                    ground_seq = y[idx]
                    for pos, (pre_idx, ground_idx) in enumerate(zip(pre_seq, ground_seq)):
                        if ground_idx == tag2idx["PAD"] or ground_idx == tag2idx["X"] or ground_idx == tag2idx["CLS"] or ground_idx == tag2idx["SEP"]:
                            continue
                        else:
                            predict_tag = idx2tag[pre_idx] if idx2tag[pre_idx] not in ["PAD", "X", "CLS", "SEP"] else "O"
                            true_tag = idx2tag[ground_idx.data.item()]
                            line = "{}\t{}\t{}\n".format(b_ntokens[idx][pos], predict_tag, true_tag)
                            fw.write(line)

        logger.info("=============={} -> {} epoch eval done=================".format(mode, epoch))
        cur_f1 = evaluate_pred_file(filepath, logger)
        to_save = False
        if mode == "val":
            res["cur_val_f1"] = cur_f1
            if res["best_val_f1"] < cur_f1:
                res["best_val_f1"] = cur_f1
                res["epoch"] = epoch
                to_save = True
            logger.info("current val best f1: {}, epoch: {}".format(res["best_val_f1"], res["epoch"]))

        if mode == "test":
            res["cur_test_f1"] = cur_f1
            if res["best_val_f1"] == res["cur_val_f1"]:
                res["best_test_f1"] = res["cur_test_f1"]
            logger.info("current test best f1: {}, epoch: {}".format(res["best_test_f1"], res["epoch"]))
            logger.info("==============train -> {} epoch eval done=================".format(epoch))
        return to_save


def train(args,logger):
    # make initialized weight of each model replica same
    seed_torch(args.seed)

    train_textdir = os.path.join(args.txtdir, "train")
    train_dataset = MMNerDataset(textdir=train_textdir, imgdir=args.imgdir)
    train_dataloader = DataLoader(train_dataset, batch_size=args.train_batch_size, collate_fn=collate_fn)

    val_textdir = os.path.join(args.txtdir, "valid")
    val_dataset = MMNerDataset(textdir=val_textdir, imgdir=args.imgdir)
    val_dataloader = DataLoader(val_dataset, batch_size=args.train_batch_size, collate_fn=collate_fn)

    test_textdir = os.path.join(args.txtdir, "test")
    test_dataset = MMNerDataset(textdir=test_textdir, imgdir=args.imgdir)
    test_dataloader = DataLoader(test_dataset, batch_size=args.train_batch_size, collate_fn=collate_fn)

# 这一步只进入 MMNerModel 的 __init__() 方法，完成模型初始化！
    model = MMNerModel()
    model = model.to(device)
    
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 2, gamma=0.8)

    res = {}
    res["cur_val_f1"] = 0.0
    res["cur_test_f1"] = 0.0
    res["best_test_f1"] = 0.0
    res["best_val_f1"] = 0.0
    res["epoch"] = -1
    start = time.time()

   
    for epoch in range(args.num_train_epoch):
        # 开始训练 
        model.train()  
        for i, batch in enumerate(train_dataloader):
            optimizer.zero_grad()
            x = batch["x"]
            b_img = batch["b_img"]
            # g_img = batch["g_img"]
            inter_matrix = batch["b_matrix"]
            text_mask = x["attention_mask"]
            y = batch["y"]

            # total_loss = model.log_likelihood(x, b_img, g_img, inter_matrix, text_mask, y)
            total_loss = model.log_likelihood(x, b_img, inter_matrix, text_mask, y)
            total_loss.backward()  # 只调用一次 backward()
            optimizer.step()

            if i % log_fre == 0:
                logger.info("EPOCH: {} Step: {} total_loss: {} ".format(epoch, i, total_loss.data))

        scheduler.step()
        to_save = predict(epoch, model, val_dataloader, logger=logger, mode="val", res=res)
        predict(epoch, model, test_dataloader, logger=logger, mode="test", res=res)
        if to_save:    # whether to save the best checkpoint
            save_model(model, args.ckpt_path)

    logger.info("================== train done! ================")
    end = time.time()
    hour = int((end-start)//3600)
    minute = int((end-start)%3600//60)

    logger.info("total time: {} hour - {} minute".format(hour, minute))

def test(args, logger):
    model = MMNerModel().to(device)
    model.load_state_dict(torch.load(args.ckpt_path, map_location="cuda:0"))

    test_textdir = os.path.join(args.txtdir, "test")
    test_dataset = MMNerDataset(textdir=test_textdir, imgdir=args.imgdir)
    test_dataloader = DataLoader(test_dataset, batch_size=args.test_batch_size, collate_fn=collate_fn)

    model.eval()
    with torch.no_grad():
        filepath = "./test_output.txt"
        with open(filepath, "w", encoding="utf8") as fw:
            for i, batch in tqdm(enumerate(test_dataloader), total=len(test_dataloader), desc="Testing"):
                b_ntokens = batch["b_ntokens"]

                x = batch["x"]
                b_img = batch["b_img"]
                # g_img = batch["g_img"]
                inter_matrix = batch["b_matrix"]
                text_mask = x["attention_mask"]
                y = batch["y"]
                # output = model(x, b_img,g_img, inter_matrix, text_mask, y)
                output = model(x, b_img, inter_matrix, text_mask, y)

                # write into file
                for idx, pre_seq in enumerate(output):
                    ground_seq = y[idx]
                    for pos, (pre_idx, ground_idx) in enumerate(zip(pre_seq, ground_seq)):
                        if ground_idx == tag2idx["PAD"] or ground_idx == tag2idx["X"] or ground_idx == tag2idx["CLS"] or ground_idx == tag2idx["SEP"]:
                            continue
                        else:
                            predict_tag = idx2tag[pre_idx] if idx2tag[pre_idx] not in ["PAD", "X", "CLS", "SEP"] else "O"
                            true_tag = idx2tag[ground_idx.data.item()]
                            line = "{}\t{}\t{}\n".format(b_ntokens[idx][pos], predict_tag, true_tag)
                            fw.write(line)
        evaluate_pred_file(filepath,logger=logger)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--do_train",action='store_true',
                        default=True,
                        help="Whether to run training.")
    parser.add_argument("--do_test",action='store_true',
                        # default=True,
                        help="Whether to run training.")
    parser.add_argument('--txtdir', type=str, 
                        default="./my_data/twitter2015/", 
                        help="text dir")
    parser.add_argument('--imgdir', type=str, 
                        # default="./data/twitter2015/image_diff/", 
                        default="./data/twitter2015/image/", 
                        help="image dir")
    parser.add_argument('--ckpt_path', type=str, 
                        default="./models/model_dis_att_ori1.pt", 
                        help="path to save or load model")
    parser.add_argument("--num_train_epoch", default=30, type=int, help="Total number of training epochs to perform.")
    parser.add_argument("--train_batch_size", default=16, type=int, help="Total batch size for training.")
    # parser.add_argument("--test_batch_size", default=32, type=int, help="Total batch size for eval.")
    parser.add_argument("--lr", default=0.0001, type=float, help="The initial learning rate for Adam.")
    parser.add_argument('--seed', type=int, default=2019, help="random seed for initialization")
    parser.add_argument('--log_dir', default='./log', type=str)
    parser.add_argument('--dataset_name', default='twitter15', type=str)
    args = parser.parse_args()

    now_time = get_local_time()
    if args.do_train:
        log_dir = os.path.join(args.log_dir, args.dataset_name + f" train {now_time}.log")
    elif args.do_test:
        log_dir = os.path.join(args.log_dir, args.dataset_name + f" test {now_time}.log")
    # logger = obtain_logger(log_dir,False) # 不需要日志
    logger = obtain_logger(log_dir) # 需要日志
    logger.info("Arguments:")
    for key, value in vars(args).items():
        logger.info(f"  {key}: {value}")

    if args.do_train:
        train(args,logger=logger)
    elif args.do_test:
        test(args,logger=logger)
    else:
        raise ValueError('At least one of `do_train`, `do_eval` must be True.')


if __name__ == "__main__":
    main()
    
# python ddp_mmner.py 
# --do_train 
# --txtdir=./my_data/twitter2015 
# --imgdir=./data/twitter2015/image_diff 
# --ckpt_path=./model_dis.pt 
# --num_train_epoch=30 
# --train_batch_size=16 
# --lr=0.0001 
# --seed=2019