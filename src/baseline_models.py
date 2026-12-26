"""Searchable twenty-model baselines; classic nets accept the actual channel count."""
from __future__ import annotations
import importlib
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from forecast_adapter import activate_sources, configuration
CLASSIC=('Ridge','SVR','RandomForest','ExtraTrees','XGBoost','LSTM','BiLSTM','GRU','TCN','Transformer')
RECENT=('DLinear','PatchTST','iTransformer','TiDE','TimesNet','TSMixer','TimeMixer','TimeXer','FreTS','SegRNN')
MODELS=(*CLASSIC,*RECENT)
TABULAR=CLASSIC[:5]
def continuous(low,high,log=False):
    return {'min':low,'max':high,**({'scale':'log10'} if log else {})}
def search_space(name):
    if name=='Ridge':return {'alpha':continuous(1e-6,1e3,True)}
    if name=='SVR':return {'C':continuous(.1,100,True),'epsilon':continuous(1e-4,.2,True),'gamma':continuous(1e-5,.1,True)}
    if name in ('RandomForest','ExtraTrees'):
        return {'n_estimators':[100,200,300],'max_depth':[3,5,8,None],'min_samples_leaf':[1,2,4,8],'max_features':continuous(.3,1.)}
    if name=='XGBoost':
        return {'n_estimators':[100,200,400],'max_depth':[2,3,4,6],'learning_rate':continuous(.01,.2,True),'subsample':continuous(.6,1.),'colsample_bytree':continuous(.6,1.),'reg_lambda':continuous(1e-3,10.,True),'min_child_weight':[1,3,5]}
    common={'learning_rate':continuous(1e-4,1e-3,True),'batch_size':[16,32,64]}
    if name in ('LSTM','BiLSTM','GRU','TCN'):
        return {**common,'hidden':[32,64,128],'layers':[1,2,3],'dropout':continuous(0.,.3)}
    if name=='DLinear':return {**common,'moving_avg':[3,5,9,13,25],'individual':[False,True]}
    if name=='FreTS':return {**common,'channel_independence':['0','1']}
    result={**common,'d_model':[32,64,128],'e_layers':[1,2,3],'dropout':continuous(0.,.3)}
    if name in ('Transformer','PatchTST','iTransformer','TimeXer'):result.update(n_heads=[2,4,8],d_ff=[64,128,256,512])
    if name in ('PatchTST','TimeXer'):result['patch_len']=[4,8,16]
    if name=='TiDE':result.update(d_ff=[64,128,256,512],d_layers=[1,2])
    if name=='TimesNet':result.update(d_ff=[64,128,256],top_k=[2,3,5])
    if name=='TimeMixer':result.update(d_ff=[64,128,256,512],down_sampling_layers=[1,2,3],moving_avg=[3,5,9,13])
    if name=='SegRNN':
        del result['e_layers']
        result['seg_len']=[2,4,8]
    if name not in MODELS:raise ValueError(name)
    return result
def decode(position,space):
    if len(position)!=len(space):raise ValueError('Search dimension differs')
    result={}
    for coordinate,(name,bounds) in zip(np.clip(position,0,1),space.items()):
        if isinstance(bounds,list):result[name]=bounds[min(int(coordinate*len(bounds)),len(bounds)-1)]
        elif bounds.get('scale')=='log10':result[name]=float(10**(np.log10(bounds['min'])+coordinate*(np.log10(bounds['max'])-np.log10(bounds['min']))))
        else:result[name]=float(bounds['min']+coordinate*(bounds['max']-bounds['min']))
    return result
class CausalConv(nn.Conv1d):
    def forward(self,x):return super().forward(F.pad(x,((self.kernel_size[0]-1)*self.dilation[0],0)))
class TemporalBlock(nn.Module):
    def __init__(self,channels,hidden,dilation,dropout):
        super().__init__()
        self.layers=nn.Sequential(CausalConv(channels,hidden,3,dilation=dilation),nn.GELU(),nn.Dropout(dropout),CausalConv(hidden,hidden,3,dilation=dilation),nn.GELU(),nn.Dropout(dropout))
        self.skip=nn.Identity() if channels==hidden else nn.Conv1d(channels,hidden,1)
    def forward(self,x):return F.gelu(self.layers(x)+self.skip(x))
class ClassicNetwork(nn.Module):
    def __init__(self,name,history,horizon,channels,params):
        super().__init__()
        self.name=name
        hidden=params.get('hidden',params.get('d_model',64));dropout=params['dropout']
        if name in ('LSTM','BiLSTM','GRU'):
            recurrent=nn.GRU if name=='GRU' else nn.LSTM
            self.rnn=recurrent(channels,hidden,num_layers=params['layers'],batch_first=True,dropout=dropout if params['layers']>1 else 0.,bidirectional=name=='BiLSTM')
            output=hidden*(2 if name=='BiLSTM' else 1)
        elif name=='TCN':
            self.tcn=nn.Sequential(*(TemporalBlock(channels if i==0 else hidden,hidden,2**i,dropout) for i in range(params['layers'])))
            output=hidden
        elif name=='Transformer':
            self.embedding=nn.Linear(channels,hidden)
            position=torch.arange(history,dtype=torch.float32)[:,None]
            frequency=torch.exp(torch.arange(0,hidden,2,dtype=torch.float32)*(-math.log(10000.)/hidden))
            encoding=torch.zeros(history,hidden);encoding[:,0::2]=torch.sin(position*frequency);encoding[:,1::2]=torch.cos(position*frequency)
            self.register_buffer('position',encoding[None])
            layer=nn.TransformerEncoderLayer(hidden,params['n_heads'],params['d_ff'],dropout,activation='gelu',batch_first=True)
            self.encoder=nn.TransformerEncoder(layer,params['e_layers'],enable_nested_tensor=False)
            output=hidden
        else:raise ValueError(name)
        self.head=nn.Sequential(nn.Dropout(dropout),nn.Linear(output,horizon))
    def forward(self,x):
        if self.name in ('LSTM','BiLSTM','GRU'):
            _,state=self.rnn(x);hidden=state if self.name=='GRU' else state[0]
            encoded=torch.cat((hidden[-2],hidden[-1]),dim=-1) if self.name=='BiLSTM' else hidden[-1]
        elif self.name=='TCN':encoded=self.tcn(x.transpose(1,2))[:,:,-1]
        else:encoded=self.encoder(self.embedding(x)+self.position[:,:x.shape[1]])[:,-1]
        return self.head(encoded)
class RecentNetwork(nn.Module):
    def __init__(self,name,history,horizon,channels,params):
        super().__init__();activate_sources();module=importlib.import_module(f'models.{name}')
        config=configuration(name,history,horizon,channels)
        for key,value in params.items():
            if key not in ('learning_rate','batch_size'):setattr(config,key,value)
        self.name,self.horizon,self.channels=name,horizon,channels;self.config=vars(config).copy()
        if name=='PatchTST':self.backbone=module.Model(config,patch_len=config.patch_len,stride=max(1,config.patch_len//2))
        elif name=='DLinear':self.backbone=module.Model(config,individual=params['individual'])
        else:self.backbone=module.Model(config)
        if name=='TiDE':
            self.backbone.feature_dim=channels-1
            self.backbone.feature_encoder=module.ResBlock(channels-1,config.d_model,self.backbone.feature_encode_dim,config.dropout)
        self.readout=nn.Linear(channels,1,bias=False);nn.init.zeros_(self.readout.weight)
        with torch.no_grad():self.readout.weight[0,-1]=1.
    def forward(self,x):
        if self.name=='TiDE':
            covariates=torch.cat((x[:,:,:-1],x.new_zeros(x.shape[0],self.horizon,self.channels-1)),dim=1)
            return self.backbone.forecast(x[:,:,-1],None,None,covariates)
        prediction=self.backbone(x,None,None,None)
        if isinstance(prediction,tuple):prediction=prediction[0]
        prediction=prediction[:,-self.horizon:]
        return prediction.squeeze(-1) if prediction.shape[-1]==1 else self.readout(prediction).squeeze(-1)
def build_network(name,params,history=64,horizon=8,channels=8):
    return (RecentNetwork if name in RECENT else ClassicNetwork)(name,history,horizon,channels,params)
def build_tabular(name,params,seed=2004,threads=8):
    from sklearn.ensemble import ExtraTreesRegressor,RandomForestRegressor
    from sklearn.linear_model import Ridge
    from sklearn.multioutput import MultiOutputRegressor
    from sklearn.svm import SVR
    if name=='Ridge':return Ridge(**params,solver='svd')
    if name=='SVR':return MultiOutputRegressor(SVR(**params,kernel='rbf'),n_jobs=1)
    if name in ('RandomForest','ExtraTrees'):
        return (RandomForestRegressor if name=='RandomForest' else ExtraTreesRegressor)(**params,random_state=seed,n_jobs=threads)
    if name=='XGBoost':
        from xgboost import XGBRegressor
        return MultiOutputRegressor(XGBRegressor(**params,objective='reg:squarederror',tree_method='hist',random_state=seed,n_jobs=threads),n_jobs=1)
    raise ValueError(name)
