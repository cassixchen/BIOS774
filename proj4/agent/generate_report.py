"""Generate a readable evidence-linked Markdown report."""
import json
from pathlib import Path
from agent.reflect_results import ask_json

def generate_report(root, objective, profile, plan, records, reflection, name, results, figures, challenges):
    root=Path(root).resolve()
    sections=['Dataset inspection','Analytical methods','Results','Overall interpretation','Limitations and next steps']
    def validate(v):
        if not isinstance(v,dict) or set(v)!=set(sections) or any(not isinstance(x,str) or not x.strip() for x in v.values()): raise ValueError('Expected all named report sections as strings')
        return v
    content=ask_json('Write a concise scientific report from supplied evidence only. Focus on the minimum evidence necessary to answer the objective; combine dataset characteristics and challenges in Dataset inspection. Avoid repeating metrics and visual observations. Return JSON object with exactly these section names as keys: '+', '.join(sections)+'. Values are Markdown prose. Cite exact relative evidence paths inline, explain metrics and baselines, distinguish observed results from proposed methods, disclose failures and limitations. Explicitly report objective coverage, evidence strength, scientific validity and outstanding challenges separately, consistent with the reflection. Do not equate unfavorable results with unmet objectives. Do not invent results or claim clinical validity. Include relevant visual observations from visual_interpretation.json in Results, cite the exact figure paths and distinguish visible observations from hypotheses. Do not claim to see anything not supported by those observations. Disclose any unreadable images. In Overall interpretation synthesize quantitative and visual findings into a direct answer to the objective, distinguish association from independent validation and compare annotation metrics only on matched evaluation cells and labels. When annotation provenance is supplied in the profile, explicitly identify the annotation method, source modality and model for the evaluated column, and explain the implications for independent validation. Do not insert image links; host adds figures.',dict(objective=objective,profile=profile,plan=plan,records=records,reflection=reflection,results=results,figures=figures,challenges=challenges),validate)
    lines=['# Automated analysis report','','## Objective','',objective,'']
    for section in sections: lines.extend(['## '+section,'',content[section],''])
    if figures:
        lines+=['## Figures','']
        for f in figures: lines += [f"![{f.get('caption',f['kind'])}]({Path(f['path']).as_posix()})",f"Source: `{f['source']}`",'']
    dest=root/(name+'.md'); dest.write_text('\n'.join(lines)+'\n'); return dest
