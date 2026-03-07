import torch
import torch.nn as nn
import torch.nn.functional as F
from layers.Transformer_Encoder import Encoder, EncoderLayer
from layers.SSWTGeoSparseAttention import GeoAttentionLayer, TopKGeoSparseAttention
from layers.Embed import DataEmbedding_inverted
import numpy as np
from scipy.stats import pearsonr
import seaborn as sns
import matplotlib.pyplot as plt

class moving_avg(nn.Module):
    """
    Moving average block to highlight the trend of time series
    """

    def __init__(self, kernel_size, stride):
        super(moving_avg, self).__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=stride, padding=0)

    def forward(self, x):
        # padding on the both ends of time series
        front = x[:, 0:1, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        end = x[:, -1:, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        x = torch.cat([front, x, end], dim=1)
        x = self.avg(x.permute(0, 2, 1))
        x = x.permute(0, 2, 1)
        return x


class series_decomp(nn.Module):
    """
    Series decomposition block
    """

    def __init__(self, kernel_size):
        super(series_decomp, self).__init__()
        self.moving_avg = moving_avg(kernel_size, stride=1)

    def forward(self, x):
        moving_mean = self.moving_avg(x)
        res = x - moving_mean
        return res, moving_mean


class SpatiotemporalMLP(nn.Module):

    def __init__(self, d_model, enc_in):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.ff1 = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(0.1)
        )

        self.ff2 = nn.Sequential(
            nn.Linear(enc_in, enc_in),
            nn.GELU(),
            nn.Dropout(0.1)
        )

    

class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        kernel_Size = 25
        self.output_attention = configs.output_attention
        self.use_norm = configs.use_norm
        self.geomattn_dropout = configs.geomattn_dropout
        self.alpha = configs.alpha
        self.kernel_size = configs.kernel_size
        self.decomp = series_decomp(kernel_Size)
        self.trend_embedding = DataEmbedding_inverted(configs.seq_len, configs.d_model,
                                                      configs.embed, configs.freq, configs.dropout)
        self.trend_encoder = nn.ModuleList([
            SpatiotemporalMLP(configs.d_model, configs.enc_in2)
            for _ in range(configs.e_layers)
        ])
        self.trend_proj = nn.Linear(configs.d_model, self.pred_len, bias=True)
        self.enc_embedding = DataEmbedding_inverted(configs.seq_len, configs.d_model,
                                                    configs.embed, configs.freq, configs.dropout)
        self.encoder = Encoder(
            [
                EncoderLayer(
                    GeoAttentionLayer(
                        TopKGeoSparseAttention(
                            False, configs.factor, attention_dropout=configs.dropout,
                            output_attention=configs.output_attention, alpha=self.alpha
                        ),
                        configs.d_model,
                        requires_grad=configs.requires_grad,
                        wv=configs.wv,
                        m=configs.m,
                        d_channel=configs.dec_in,
                        kernel_size=self.kernel_size,
                        geomattn_dropout=self.geomattn_dropout
                    ),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation,
                ) for l in range(configs.e_layers)
            ],
        )
        self.residual_proj = nn.Linear(configs.d_model, self.pred_len, bias=True)
        self.wavelet_embeddings = []
        for layer in self.encoder.attn_layers:
            self.wavelet_embeddings.append(layer.attention.swt)
    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        if self.use_norm:
            means = x_enc.mean(1, keepdim=True).detach()
            x_enc = x_enc - means
            stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
            x_enc = x_enc / stdev
        residual, trend = self.decomp(x_enc)

        _, _, N = residual.shape
        enc_out = self.enc_embedding(residual, None)
        enc_out, attns = self.encoder(enc_out, attn_mask=None)
        res_out = self.residual_proj(enc_out).permute(0, 2, 1)[:, :, :N]

        trend_enc = self.trend_embedding(trend, None)
        for layer in self.trend_encoder:
            trend_enc = layer(trend_enc)
        trend_out = self.trend_proj(trend_enc).permute(0, 2, 1)[:, :, :N]

        dec_out = res_out + trend_out

        if self.use_norm:
            dec_out = dec_out * stdev[:, 0, :].unsqueeze(1) + means[:, 0, :].unsqueeze(1)

        return dec_out, attns

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        dec_out, attns = self.forecast(x_enc, None, None, None)
        return dec_out, attns

