"""Execute validated modules using argument arrays and isolated step directories."""
import json, subprocess, sys
from pathlib import Path
from analysis.tool_registry import TOOL_REGISTRY
from agent.validate_plan import validate_plan
ROOT=Path(__file__).resolve().parents[1]
def execute_plan(plan, profile, output_dir):
    from agent.inspect_resources import inspect_resources
    validate_plan(plan,profile.get('pipeline_format',profile['format']),profile,inspect_resources(Path(output_dir).parent))
    root=Path(output_dir).resolve(); root.mkdir(parents=True,exist_ok=True)
    paths={'source':Path(profile['source'])}; records=[]
    (root/'execution_records.json').write_text('[]')
    for s in plan['steps']:
        sid,t=s['id'],s['tool']; dest=root/sid
        dest.mkdir(exist_ok=False)
        rec={'id':sid,'tool':t,'status':'failed'}
        try:
            inputs=[paths[i] for i in s['inputs']]
            module=TOOL_REGISTRY[t]['module']; params=[]
            for k,v in s['parameters'].items(): params.extend(['--'+k.replace('_','-'),str(v)])
            def run(args):
                with (dest.parent/(dest.name+'.log')).open('a') as log:
                    subprocess.run([sys.executable,'-m',module,*map(str,args),*params],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=7200)
            if t.startswith('prepare_'):
                src=inputs[0]
                if t=='prepare_rna_atac' and src.is_dir(): src=src/'filtered_feature_bc_matrix.h5'
                run(['--source',src,'--output',dest])
            elif t=='evaluate_embeddings':
                run(['--data-dir',inputs[0],'--embedding-dir',inputs[1],'--output-dir',dest])
            elif t=='evaluate_generation':
                run(['--data-dir',inputs[0],'--model-dir',inputs[1],'--output-dir',dest])
            elif t in ('vae','gan','flow','diffusion'):
                from analysis.common.generation_input import validate_generation_input
                validate_generation_input(inputs[0],s['parameters']['modality'])
                run(['--data-dir',inputs[0],'--output-dir',dest])
            elif t=='evaluate_representation':
                run(['--data-dir',inputs[0],'--model-dir',inputs[1]])
            elif t=='evaluate_retrieval': run(['--model-dir',inputs[0]])
            else: run(['--data-dir',inputs[0],'--output-dir',dest])
            paths[sid]=dest; rec['status']='success'
            if t in ('evaluate_representation','evaluate_retrieval'):
                import shutil
                model=inputs[-1]
                for f in model.glob('*metrics.json'): shutil.copy2(f,dest/f.name)
        except Exception as e: rec['error']=str(e)
        records.append(rec)
        (root/'execution_records.json').write_text(json.dumps(records,indent=2))
    return records
