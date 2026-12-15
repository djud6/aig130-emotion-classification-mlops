from __future__ import annotations
import csv, json
from pathlib import Path
import torch, mlflow
from transformers import pipeline
ROOT=Path(__file__).resolve().parent
BASE=ROOT/'john_baseline'; OUT=ROOT/'results'; OUT.mkdir(exist_ok=True)
CFG=json.loads((ROOT/'model_config.json').read_text(encoding='utf-8')); LABELS=CFG['labels']
def metrics(actual,pred):
 n=len(actual); per={}
 for lab in LABELS:
  tp=sum(a==lab and p==lab for a,p in zip(actual,pred)); fp=sum(a!=lab and p==lab for a,p in zip(actual,pred)); fn=sum(a==lab and p!=lab for a,p in zip(actual,pred)); support=sum(a==lab for a in actual)
  pr=tp/(tp+fp) if tp+fp else 0.; rc=tp/(tp+fn) if tp+fn else 0.; f1=2*pr*rc/(pr+rc) if pr+rc else 0.
  per[lab]={'precision':pr,'recall':rc,'f1':f1,'support':support}
 return {'accuracy':sum(a==p for a,p in zip(actual,pred))/n,'macro_precision':sum(per[l]['precision'] for l in LABELS)/len(LABELS),'macro_recall':sum(per[l]['recall'] for l in LABELS)/len(LABELS),'macro_f1':sum(per[l]['f1'] for l in LABELS)/len(LABELS),'per_class':per}
def write_csv(path,headers,rows):
 with path.open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.DictWriter(f,fieldnames=headers); w.writeheader(); w.writerows(rows)
def main():
 with (BASE/'test_predictions.csv').open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
 if len(rows)!=2000: raise ValueError(f'Expected 2,000 test rows; got {len(rows)}')
 actual=[r['actual_emotion'].strip().lower() for r in rows]; baseline=[r['predicted_emotion'].strip().lower() for r in rows]
 if set(actual)-set(LABELS) or set(baseline)-set(LABELS): raise ValueError('John CSV has unsupported labels')
 saved=json.loads((BASE/'evaluation_metrics.json').read_text(encoding='utf-8'))
 torch.set_num_threads(min(4,torch.get_num_threads()))
 clf=pipeline('text-classification',model=CFG['model_id'],revision=CFG['revision'],device=-1)
 texts=[r['text'] or '' for r in rows]; outputs=clf(texts,truncation=True,batch_size=16)
 hf=[str(o['label']).strip().lower() for o in outputs]; scores=[float(o['score']) for o in outputs]
 if len(hf)!=len(rows) or set(hf)-set(LABELS): raise ValueError('Hugging Face output count or labels do not match')
 write_csv(OUT/'test_predictions_comparison.csv',['text','actual_emotion','automl_prediction','huggingface_prediction','huggingface_score'],[{'text':r['text'],'actual_emotion':a,'automl_prediction':b,'huggingface_prediction':h,'huggingface_score':f'{s:.8f}'} for r,a,b,h,s in zip(rows,actual,baseline,hf,scores)])
 bm=metrics(actual,baseline); hm=metrics(actual,hf)
 summary={'dataset':'dair-ai/emotion saved test split','test_rows':len(rows),'labels':LABELS,'huggingface_model_id':CFG['model_id'],'huggingface_revision':CFG['revision'],'huggingface_license':CFG['license'],'automl_recomputed_from_saved_predictions':{k:v for k,v in bm.items() if k!='per_class'},'john_metrics_file':{k:saved.get(k) for k in ['test_accuracy','test_macro_precision','test_macro_recall','test_macro_f1']},'huggingface_metrics':{k:v for k,v in hm.items() if k!='per_class'},'comparison_note':'Both models use the same 2,000 saved test rows and six labels. AutoML results are recomputed from John’s stored predictions; this run did not reload John’s classifier because Windows blocked a scikit-learn native component. HF used its tokenizer on raw text with truncation; John’s saved AutoML predictions are retained.'}
 (OUT/'comparison_metrics.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
 write_csv(OUT/'metrics_comparison.csv',['model','accuracy','macro_precision','macro_recall','macro_f1'],[{'model':'John AutoML, saved predictions',**{k:bm[k] for k in ['accuracy','macro_precision','macro_recall','macro_f1']}},{'model':'Hugging Face, same test rows',**{k:hm[k] for k in ['accuracy','macro_precision','macro_recall','macro_f1']}}])
 write_csv(OUT/'huggingface_classification_report.csv',['label','precision','recall','f1','support'],[{'label':l,**hm['per_class'][l]} for l in LABELS])
 write_csv(OUT/'huggingface_confusion_matrix.csv',['actual']+LABELS,[dict(actual=a,**{p:sum(x==a and y==p for x,y in zip(actual,hf)) for p in LABELS}) for a in LABELS])
 tracking_uri=f"sqlite:///{(ROOT/'mlflow.db').resolve().as_posix()}"
 mlflow.set_tracking_uri(tracking_uri)
 experiment_name='AIG130_Christian_HF_vs_AutoML_Package'
 if mlflow.get_experiment_by_name(experiment_name) is None:
  mlflow.create_experiment(experiment_name,artifact_location=(ROOT/'mlartifacts').resolve().as_uri())
 mlflow.set_experiment(experiment_name)
 with mlflow.start_run(run_name='same_saved_test_split_2000') as run:
  mlflow.log_params({'dataset':'dair-ai/emotion','test_rows':len(rows),'hf_model_id':CFG['model_id'],'hf_revision':CFG['revision'],'hf_license':CFG['license'],'label_count':len(LABELS),'hf_batch_size':16,'hf_truncation':True,'automl_source':'John saved prediction CSV'})
  for key,value in bm.items():
   if key!='per_class': mlflow.log_metric('automl_'+key,float(value))
  for key,value in hm.items():
   if key!='per_class': mlflow.log_metric('huggingface_'+key,float(value))
  for name in ['comparison_metrics.json','metrics_comparison.csv','huggingface_classification_report.csv','huggingface_confusion_matrix.csv']: mlflow.log_artifact(str(OUT/name),artifact_path='summary')
  (OUT/'mlflow_run.json').write_text(json.dumps({'experiment':'AIG130_Christian_HF_vs_AutoML_Package','run_id':run.info.run_id,'tracking_uri':tracking_uri},indent=2),encoding='utf-8')
 print(json.dumps(summary,indent=2)); print('MLflow run:',(OUT/'mlflow_run.json').read_text(encoding='utf-8'))
if __name__=='__main__': main()
