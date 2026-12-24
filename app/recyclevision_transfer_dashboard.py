"""Run: streamlit run app/recyclevision_transfer_dashboard.py
Optional read-only view of the training extension results.
"""
from pathlib import Path
import json

import pandas as pd
import streamlit as st

st.set_page_config(page_title='RecycleVision | Transfer Learning',layout='wide',page_icon='♻️')
st.title('♻️ RecycleVision — Domain Adaptation Lab')
st.caption('Scientific comparison: guided zero-shot vs adapted SAM, then autonomous YOLO and YOLO→SAM. Data is loaded from local experiment files.')

def load_table(path):
    path=Path(path)
    if not path.is_file():
        st.info(f'File not found: {path}. Run the corresponding experiment first.')
        return None
    return pd.read_csv(path)

def load_json(path):
    path=Path(path)
    if path.is_file():return json.loads(path.read_text())
    st.info(f'File not found: {path}')
    return None

baseline_path=st.sidebar.text_input('Original validation CSV', 'results/packwise_validation_full/results.csv')
tuned_path=st.sidebar.text_input('Fine-tuned SAM validation CSV', 'results/sam_finetune/evaluation_val/results.csv')
train_hist=st.sidebar.text_input('SAM training history', 'results/sam_finetune/history.csv')
auto_json=st.sidebar.text_input('Automatic benchmark summary','results/automatic_comparison/summary.json')

sam_tab,auto_tab,notes_tab=st.tabs(['Guided segmentation','Automatic pipelines','Protocol'])
with sam_tab:
    st.subheader('Fine-tuned vs zero-shot SAM (same reference boxes)')
    base=load_table(baseline_path)
    tuned=load_table(tuned_path)
    if base is not None and tuned is not None:
        keys=['split','image_id','annotation_id']
        pivot=base[base.method.isin(['SAM','GrabCut'])].pivot_table(index=keys,columns='method',values='iou',aggfunc='first').reset_index()
        adapted=tuned[tuned.method=='SAM_finetuned'][keys+['iou']].rename(columns={'iou':'SAM_finetuned'})
        merged=pivot.merge(adapted,on=keys,how='inner')
        if not merged.empty:
            cols=st.columns(4)
            for col,name in zip(cols,['GrabCut','SAM','SAM_finetuned','SAM_finetuned']):
                val=(merged['SAM_finetuned']-merged['SAM']).mean() if col is cols[3] else merged[name].mean()
                label='Tuned − original SAM IoU' if col is cols[3] else f'{name} mean IoU'
                col.metric(label,f'{val:.4f}')
            st.bar_chart(merged[['GrabCut','SAM','SAM_finetuned']].mean(),horizontal=True)
            st.write(f'Paired objects: {len(merged)}')
            st.scatter_chart(merged,x='SAM',y='SAM_finetuned')
            st.dataframe(merged.sort_values('SAM_finetuned').head(30),use_container_width=True)
        else:st.warning('No matched image and annotation IDs; check input CSV split settings.')
    hist=load_table(train_hist)
    if hist is not None:
        st.subheader('Training trajectory (validation model selection)')
        st.line_chart(hist.set_index('epoch')[['val_mean_iou']])
        st.dataframe(hist)
with auto_tab:
    st.subheader('Automatic object detection and instance segmentation')
    js=load_json(auto_json)
    if js:
        st.json(js['summary'])
        table=pd.DataFrame.from_dict(js['summary'],orient='index')
        st.dataframe(table,use_container_width=True)
        st.caption('Mask F1@0.5 and missed-object-inclusive recall are appropriate for automatic pipelines. Do not rank them against oracle-box mean IoU.')
with notes_tab:
    st.markdown('''
    **Primary academic experiment:** zero-shot SAM (no retraining) vs GrabCut, on reference boxes.\n
    **Supplementary experiment A:** train SAM mask decoder on train images; select checkpoint using val; compare paired object IDs using the same oracle boxes.\n
    **Supplementary experiment B:** train one-class YOLO segmentation on train; validate using object-level mask F1/recall. Compare native YOLO masks to SAM refined masks from identical predicted YOLO boxes.\n
    **Test-set limitation:** the team has already inspected previous test metrics; new evaluations on that split are follow-on, not a genuinely fresh blind holdout.\n
    **No deployment claims:** these tools are research prototypes, not validated real-time industrial recycling controls.
    ''')
