"""Single-command objective-driven analysis."""
import argparse,json
from pathlib import Path
from analysis.common.inspect_dataset import inspect_dataset
from agent.generate_plan import generate_plan
from agent.validate_plan import validate_plan
from agent.execute_plan import execute_plan
from agent.identify_challenges import identify_challenges
from agent.report_results import report_results

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',required=True); p.add_argument('--objective',required=True); p.add_argument('--output-dir',required=True)
    p.add_argument('--report-name',default='generated_report_1'); p.add_argument('--plan-file',help='Use a supplied plan for reproducible testing instead of Codex')
    a=p.parse_args(); root=Path(a.output_dir).resolve(); root.mkdir(parents=True,exist_ok=False)
    profile=inspect_dataset(a.data_dir); (root/'data_profile.json').write_text(json.dumps(profile,indent=2))
    challenges=identify_challenges(profile,a.objective,root)
    plan=json.loads(Path(a.plan_file).read_text()) if a.plan_file else generate_plan(profile,a.objective,root,challenges=challenges)
    validate_plan(plan,profile.get('pipeline_format',profile['format']),profile)
    (root/'proposed_plan.json').write_text(json.dumps(plan,indent=2))
    records=execute_plan(plan,profile,root/'steps')
    report=report_results(root,a.objective,profile,challenges,plan,root/'steps',a.report_name)
    print(report); return int(not records or any(r['status']!='success' for r in records))
if __name__=='__main__': raise SystemExit(main())
