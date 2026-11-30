"""Run reporting on existing execution outputs without retraining."""
import argparse,json
from pathlib import Path
from agent.collect_results import collect_results
from agent.audit_results import audit_results
from agent.reflect_results import reflect_results
from agent.visualize_results import visualize_results
from agent.generate_report import generate_report

def verify_outputs(root, report, figures=()):
    root=Path(root)
    required=[root/n for n in ('data_profile.json','analytical_challenges.json','proposed_plan.json','execution_records.json','artifact_audit.json','analysis_results.json','reflection.json','visualizations.json','visual_interpretation.json')]+[Path(report)]+[root/Path(f['path']) for f in figures]
    missing=[str(p) for p in required if not p.is_file() or not p.stat().st_size]
    if missing: raise RuntimeError(f'Missing artifacts: {missing}')
    return True


def report_results(root, objective, profile, challenges, plan, execution_dir, name):
    root=Path(root).resolve(); root.mkdir(parents=True,exist_ok=True)
    records=json.loads((Path(execution_dir)/'execution_records.json').read_text())
    def save(name,value): (root/name).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    for filename,value in [('data_profile.json',profile),('analytical_challenges.json',challenges),('proposed_plan.json',plan),('execution_records.json',records)]: save(filename,value)
    audit=audit_results(execution_dir,records); save('artifact_audit.json',audit)
    from agent.extra_evaluation import augment
    augment(root,plan,records,objective,execution_dir)
    results=collect_results(execution_dir,records)
    results['evidence']['artifact_audit.json']={'data':audit,'duplicates':[]}
    figures=visualize_results(results,objective,{},execution_dir,root/'figures'); save('visualizations.json',figures)
    from agent.refresh_figures import refresh
    if Path(execution_dir).resolve()==root/'steps':
        refresh(root)
    figures=json.loads((root/"visualizations.json").read_text())
    from agent.interpret_figures import interpret_figures
    observations=interpret_figures(root,figures,objective,profile,plan,results)
    save('visual_interpretation.json',observations)
    results['evidence']['visual_interpretation.json']={'data':observations,'duplicates':[]}
    save('analysis_results.json',results)
    reflection=reflect_results(records,objective,profile,plan,challenges,results); save('reflection.json',reflection)
    report=generate_report(root,objective,profile,plan,records,reflection,name,results,figures,challenges)
    verify_outputs(root,report,figures); return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('inspection','challenges','plan','execution-dir','objective','output-dir','report-name'): p.add_argument('--'+arg,required=True)
    a=p.parse_args(); load=lambda path:json.loads(Path(path).read_text())
    print(report_results(a.output_dir,a.objective,load(a.inspection),load(a.challenges),load(a.plan),a.execution_dir,a.report_name))
if __name__=='__main__': main()
