"""Allowlisted execution contracts; no arbitrary commands or paths from the planner."""
import re
from analysis.tool_registry import TOOL_REGISTRY
# tool: input types, output type, permitted scalar parameters
INT=(int,1,100000)
SEED=(int,0,2147483646)
PREP=('none','standard','log_normalize')
CONTRACTS={
 'prepare_image_text':(['image_text'],'prepared_multimodal',{'train_size':INT,'validation_size':INT,'eval_size':INT,'seed':SEED,'image_encoder':('resnet18','color-histogram'),'device':('auto','cpu','mps')}),
 'prepare_rna_atac':(['rna_atac'],'prepared_multimodal',{'train_size':INT,'eval_size':INT,'validation_size':(int,0,100000),'seed':SEED,'rna_components':INT,'atac_components':INT}),
 'adapt_features':(['prepared_multimodal'],'tabular',{'view':('mod1','mod2','integrated'),'label_column':('annotation_column',)}),
 'pca':(['tabular'],'embedding',{'preprocessing':PREP}),
 'representation':(['prepared_multimodal'],'representation_model',{'method':('contrastive','selfsupervised'),'encoder1':('linear','mlp','deep-mlp'),'encoder2':('linear','mlp','deep-mlp'),'epochs':(int,1,100),'batch_size':(int,2,1024),'latent_dim':(int,2,512),'seed':SEED}),
 'evaluate_representation':(['prepared_multimodal','representation_model'],'metrics',{}),
 'evaluate_retrieval':(['representation_model'],'metrics',{}),
}
# Inherited methods use the existing prepared tabular layout.
NEIGHBORS=(int,2,100)
RATE=(float,1e-7,0.1)
METRIC=('euclidean','manhattan','cosine')
for name, extra in {
    'kernelpca':{'kernel':('linear','poly','rbf','sigmoid','cosine'),'gamma':(float,1e-8,100)},
    'isomap':{'n_neighbors':NEIGHBORS,'metric':METRIC},
    'lle':{'n_neighbors':(int,3,100)},
    'lapleigen':{'n_neighbors':NEIGHBORS,'random_state':SEED},
    'mds':{'random_state':SEED},
    'tsne':{'perplexity':(float,1,100),'init':('pca','random'),'random_state':SEED},
    'umap':{'n_neighbors':NEIGHBORS,'min_dist':(float,0,1),'metric':METRIC,'random_state':SEED},
}.items():
    CONTRACTS[name]=(['tabular'],'embedding',dict(preprocessing=PREP,**extra))
CONTRACTS['evaluate_embeddings']=(['tabular','embedding'],'metrics',{'n_neighbors':NEIGHBORS})
GEN={'modality':('image','scrna'),'epochs':(int,1,100),'batch_size':(int,2,1024),'hidden_dim':(int,2,2048),'learning_rate':RATE,'num_samples':(int,2,1000),'preprocessing':PREP,'seed':SEED}
for name, extra in {'vae':{'latent_dim':(int,2,512),'beta':(float,0,10)},'gan':{'latent_dim':(int,2,512)},'flow':{'latent_dim':(int,2,512),'num_layers':(int,2,20)},'diffusion':{'diffusion_steps':(int,2,1000)}}.items():
    CONTRACTS[name]=(['tabular'],'generative_model',dict(GEN,**extra))
CONTRACTS['evaluate_generation']=(['tabular','generative_model'],'metrics',{'modality':('image','scrna')})
CONTRACTS['prepare_images']=(['image_text'],'tabular',{'train_size':INT,'eval_size':INT,'validation_size':(int,0,100000),'size':(int,28,64),'seed':SEED})
CONTRACTS['prepare_counts']=(['rna_atac'],'tabular',{'train_size':INT,'eval_size':INT,'validation_size':(int,0,100000),'n_features':INT,'seed':SEED})
def validate_plan(plan, source_type, profile=None, resources=None):
    from agent.resource_constraints import check_preparation
    types={'source':source_type}
    evaluated=set(); model_sources={}; generation_modalities={}
    steps=plan['steps']
    if not isinstance(steps,list) or len(steps)>20: raise ValueError('Expected 0–20 steps')
    if not steps and not plan.get('limitations'): raise ValueError('Unsupported plan must explain limitations')
    for s in steps:
        sid,tool=s['id'],s['tool']
        if not isinstance(sid,str) or not re.fullmatch(r'[A-Za-z][A-Za-z0-9_-]{0,63}',sid) or sid in types: raise ValueError('Invalid step ID')
        if tool not in CONTRACTS: raise ValueError(f'Unsupported executable tool: {tool}')
        ins,out,allowed=CONTRACTS[tool]
        if [types.get(i) for i in s['inputs']]!=ins and not (tool in ('prepare_images','prepare_counts') and s['inputs']==['source'] and source_type=='unregistered'): raise ValueError(f'Incompatible inputs: {sid}')
        p=s['parameters']
        if not isinstance(p,dict) or set(p)-set(allowed): raise ValueError(f'Unknown parameters: {sid}')
        for k,v in p.items():
            rule=allowed[k]
            if rule[0] == 'annotation_column':
                candidates = {c['column'] for c in (profile or {}).get('discovery',{}).get('label_candidates',[])}
                ok = isinstance(v,str) and (v in ('auto','none') or v in candidates)
            elif rule[0] is int:
                ok=type(v) is int and rule[1]<=v<=rule[2]
            elif rule[0] is float: ok=type(v) in (int,float) and rule[1]<=v<=rule[2]
            else: ok=isinstance(v,str) and v in rule
            if not ok: raise ValueError(f'Invalid parameter {k}: {sid}')
        if tool=='prepare_images' and p.get('size',32) not in (28,32,64): raise ValueError('Unsupported image size')
        if profile is not None: check_preparation(tool,p,profile,resources or {})
        if tool=='representation' and 'method' not in p: raise ValueError('Representation method required')
        if out in ('embedding','generative_model','representation_model'): model_sources[sid]=s['inputs'][0]
        if out=='generative_model':
            if 'modality' not in p: raise ValueError('Generation requires explicit modality')
            generation_modalities[sid]=p['modality']
        if tool in ('evaluate_embeddings','evaluate_generation'):
            data,model=s['inputs']
            if model_sources[model]!=data: raise ValueError('Evaluation must use the model source dataset')
            if tool=='evaluate_generation' and p.get('modality')!=generation_modalities[model]: raise ValueError('Generation evaluation requires matching modality')
        if tool=='evaluate_representation':
            data,model=s['inputs']
            if model_sources[model]!=data: raise ValueError('Evaluation must use the model training dataset')
            evaluated.add(model)
        if tool=='evaluate_retrieval' and s['inputs'][0] not in evaluated: raise ValueError('Retrieval requires prior representation evaluation')
        types[sid]=out
    return plan
