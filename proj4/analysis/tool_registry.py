"""Declarative tool inventory. Execution and parameter validation belong to the agent."""
TOOL_REGISTRY={}

def register(name,module,inputs,outputs,**metadata):
    TOOL_REGISTRY[name]={'module':module,'inputs':inputs,'outputs':outputs,**metadata}

for name in ('pca','kernelpca','mds','isomap','lle','lapleigen','tsne','umap'):
    register(name,'analysis.exploratory.run_'+name,['tabular'],['embedding','metrics'],family='exploratory',requires_labels=False)
for name in ('vae','gan','flow','diffusion'):
    register(name,'analysis.generative.train_'+name,['image','scrna'],['generative_model'],family='generative',requires_labels=False)
register('representation','analysis.multimodal.train_representation',['prepared_multimodal'],['representation_model'],family='multimodal',requires_pairs=True,methods=['contrastive','selfsupervised','supervised'],supervised_requires_labels=True)
register('adapt_features','analysis.common.data_adapters',['prepared_multimodal'],['tabular'],family='preprocessing')
register('evaluate_representation','analysis.multimodal.evaluate_representation',['prepared_multimodal','representation_model'],['metrics','embeddings'],family='evaluation')
register('evaluate_retrieval','analysis.multimodal.evaluate_retrieval',['representation_model'],['metrics'],family='evaluation')
register('evaluate_generation','analysis.generative.evaluate_generation',['image_or_scrna','generative_model'],['metrics'],family='evaluation')
register('evaluate_embeddings','analysis.exploratory.evaluate_embeddings',['tabular','embedding'],['metrics'],family='evaluation')
register('prepare_image_text','analysis.multimodal.prepare_image_text',['image_text'],['prepared_multimodal'],family='preprocessing')
register('prepare_rna_atac','analysis.multimodal.prepare_rna_atac',['rna_atac'],['prepared_multimodal'],family='preprocessing')

# The executable contracts use prepared tabular data, not raw image folders or HDF5.
for name in ('vae','gan','flow','diffusion'):
    TOOL_REGISTRY[name].update(inputs=['tabular'], description='Generate unimodal samples from prepared 28x28 RGB pixel tables or raw single-cell RNA count tables. Explicit modality required; not for arbitrary embeddings or raw multimodal data.', limitations='Requires train.csv, eval.csv, schema.json; RNA metadata must use sample_id/cell_type. Existing models are unimodal.')
TOOL_REGISTRY['evaluate_generation'].update(inputs=['tabular','generative_model'],description='Evaluate generated samples against real data using the matching modality and source.')
for name in ('mds','lapleigen','tsne'):
    TOOL_REGISTRY[name].update(supports_out_of_sample_transform=False, limitations='Training-only exploratory embedding; no held-out transform. May be expensive for large datasets.')
for name in ('pca','kernelpca','isomap','lle','umap'):
    TOOL_REGISTRY[name].update(supports_out_of_sample_transform=True, limitations='Requires prepared numerical features; check sample size and memory before fitting.')
TOOL_REGISTRY['evaluate_embeddings'].update(description='Compute neighborhood trustworthiness for a selected embedding; held-out score only when transform exists.')
register('prepare_images','analysis.common.prepare_images',['image_text'],'tabular',family='preprocessing',description='Prepare raw image folders for unconditional generation (also unregistered sources with observed images); preserve recognized partitions; RGB aspect-preserving padding to 28, 32 or 64 square pixels; captions unused.')
register('prepare_counts','analysis.common.prepare_counts',['rna_atac'],'tabular',family='preprocessing',description='Extract raw RNA counts from feature-annotated 10x HDF5 (also unregistered compatible sources); select detected genes using training cells only; no invented labels.')
for name in ('vae','gan','flow','diffusion'):
    TOOL_REGISTRY[name].update(description='Unconditional generation from prepared RGB pixel tables (28, 32 or 64 square) or raw RNA count tables. Explicit modality required.',limitations='Not text-conditioned or multimodal; low-resolution image generation is exploratory, not clinical quality.')

from agent.resource_constraints import PIXEL_LIMIT, COUNT_LIMIT, IMAGE_ENCODING_LIMIT
TOOL_REGISTRY['prepare_images'].update(resource_constraint=f'(train_size + validation_size + eval_size) * 3 * size**2 <= {PIXEL_LIMIT}',partition_behavior='For train/valid sources without test, validation and final eval are disjoint subsets of valid; captions unused.')
TOOL_REGISTRY['prepare_counts'].update(resource_constraint=f'(train_size + validation_size + eval_size) * n_features <= {COUNT_LIMIT}',partition_behavior='Disjoint random cells; training-only gene selection.')
TOOL_REGISTRY['prepare_image_text'].update(resource_constraint=f'Total encoded pairs <= {IMAGE_ENCODING_LIMIT} (project runtime policy)',partition_behavior='Training and validation drawn from official train; final eval from official valid; text fitting train only.')
TOOL_REGISTRY['evaluate_representation'].update(metrics=['positive/negative cosine means and gap','pairwise AUC estimate','alignment','uniformity','effective rank'],partition_behavior='Final eval.csv; also saves train embeddings.')
TOOL_REGISTRY['evaluate_retrieval'].update(metrics=['bidirectional Recall@1/5/10/20/50/100','MRR','median and mean rank','random recall baseline'],partition_behavior='Final eval embeddings; requires preceding representation evaluation; exact paired-row relevance.')
TOOL_REGISTRY['evaluate_generation'].update(partition_behavior='Reads train.csv and final eval.csv; compares synthetic and held-out summary statistics and train-to-held-out baseline; nearest-neighbor distances to training.')


TOOL_REGISTRY['adapt_features'].update(description='Select mod1, mod2, or integrated from the SAME prepared paired dataset. Each produces tabular train/eval features with matching cell IDs; integrated uses train-fitted scaling and equal nominal block weights. Use separate adapt_features steps for desired views, then select original dimensionality reduction tools and evaluate_embeddings for each. For RNA-ATAC these are RNA, ATAC, and their balanced concatenation. Use preprocessing=none on adapted features to preserve weighting.')

TOOL_REGISTRY['adapt_features']['description'] += ' Optional label_column: auto (lowest cardinality), none, or a discovered sample annotation column. Use the same column across views. Labels and confidence scores are excluded from features; predicted labels are visualization metadata, not ground truth.'
