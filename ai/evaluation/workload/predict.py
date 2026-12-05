"""Predict mean output length using the trained CASTILLO model."""
import argparse,json
from pathlib import Path
import joblib,pandas as pd
from train import features

def main():
    p=argparse.ArgumentParser(); p.add_argument('--prompt',required=True); p.add_argument('--model',required=True); p.add_argument('--input-tokens',required=True,type=int); p.add_argument('--temperature',type=float,default=.7); p.add_argument('--top-p',type=float,default=.8); p.add_argument('--top-k',type=int,default=20); p.add_argument('--artifacts',default=str(Path(__file__).parent/'results')); a=p.parse_args()
    meta=json.loads((Path(a.artifacts)/'metrics.json').read_text())
    if a.model not in meta['models']: p.error('Uncalibrated model: select a model listed in metrics.json; unseen models require validation.')
    frame=pd.DataFrame([{'prompt_text':a.prompt,'model':a.model,'input_size':a.input_tokens,'temp':a.temperature,'top_p':a.top_p,'top_k':a.top_k}])
    estimator=joblib.load(Path(a.artifacts)/'model.joblib')
    print(json.dumps({'expected_output_tokens':round(max(1,float(estimator.predict(features(frame))[0])),1),'estimator':meta['selected_model'],'target':'mean retained response length','hard_generation_cap':None}))
if __name__=='__main__': main()
