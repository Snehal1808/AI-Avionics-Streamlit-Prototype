import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="AI Avionics Health Monitor", page_icon="✈️", layout="wide")
FEATURES = ["temperature_c", "pressure_kpa", "vibration_g", "voltage_v", "current_a", "rpm", "airflow_l_s"]
FAULTS = ["normal", "cooling_fault", "hydraulic_fault", "electrical_fault", "mechanical_fault"]
DISPLAY = {"normal":"Normal operation", "cooling_fault":"Cooling-system fault",
           "hydraulic_fault":"Hydraulic-pressure fault", "electrical_fault":"Electrical fault",
           "mechanical_fault":"Mechanical fault"}
PRESETS = {
    "Nominal operation":[42,210,.18,28,12,6000,35],
    "Cooling-system anomaly":[63,210,.18,28,12,6000,23],
    "Hydraulic-pressure anomaly":[42,150,.18,28,12,6000,35],
    "Electrical anomaly":[42,210,.18,33,15,6000,35],
    "Mechanical anomaly":[42,210,.55,28,12,6500,35],
}

@st.cache_data
def make_data(n=1600, seed=42):
    rng=np.random.default_rng(seed)
    base=np.array([42.,210.,.18,28.,12.,6000.,35.])
    sd=np.array([2.5,8.,.035,.7,1.,180.,3.])
    parts=[]
    for fault in FAULTS:
        x=rng.normal(base,sd,(n,len(FEATURES)))
        if fault=="cooling_fault":
            x[:,0]+=rng.normal(17,4,n); x[:,6]-=rng.normal(9,2,n)
        elif fault=="hydraulic_fault": x[:,1]-=rng.normal(55,12,n)
        elif fault=="electrical_fault":
            x[:,3]+=rng.choice([-1,1],n)*rng.normal(4.5,1,n); x[:,4]+=rng.normal(3,1.2,n)
        elif fault=="mechanical_fault":
            x[:,2]+=rng.normal(.35,.1,n); x[:,5]+=rng.normal(500,180,n)
        x=np.maximum(x,[0,20,0,0,0,0,0])
        d=pd.DataFrame(x,columns=FEATURES); d["fault_type"]=fault
        d["is_anomaly"]=int(fault!="normal"); parts.append(d)
    df=pd.concat(parts,ignore_index=True)
    df.insert(0,"timestamp",pd.date_range("2026-01-01",periods=len(df),freq="s"))
    return df.sample(frac=1,random_state=seed).reset_index(drop=True)

@st.cache_resource
def train(_data):
    normal=_data.loc[_data.fault_type=="normal",FEATURES]
    detector=Pipeline([("scale",StandardScaler()),("iforest",IsolationForest(
        n_estimators=200,contamination=.03,random_state=42))]).fit(normal)
    Xtr,Xte,ytr,yte=train_test_split(_data[FEATURES],_data.fault_type,
        test_size=.2,random_state=42,stratify=_data.fault_type)
    clf=Pipeline([("scale",StandardScaler()),("rf",RandomForestClassifier(
        n_estimators=220,max_depth=14,class_weight="balanced",random_state=42,n_jobs=-1))])
    clf.fit(Xtr,ytr)
    pred=clf.predict(Xte)
    report=classification_report(yte,pred,output_dict=True,zero_division=0)
    cm=confusion_matrix(yte,pred,labels=clf.classes_)
    return detector,clf,report,cm,clf.classes_

st.title("✈️ AI-Based Avionics Fault Detection")
st.write("Streamlit-first prototype for anomaly detection and fault classification using simulated subsystem telemetry.")
st.warning("Educational demonstration only. All telemetry is synthetic and illustrative, not real aircraft data or validated operating limits. Never use for flight or maintenance decisions.")

df=make_data()
detector,clf,report,cm,classes=train(df)

with st.sidebar:
    st.header("Telemetry input")
    scenario=st.selectbox("Simulated scenario",list(PRESETS))
    defaults=PRESETS[scenario]
    labels=["Temperature (°C)","Pressure (kPa)","Vibration (g)","Voltage (V)","Current (A)","RPM","Airflow (L/s)"]
    with st.form("input_form"):
        vals={}
        for f,label,default in zip(FEATURES,labels,defaults):
            vals[f]=st.number_input(label,value=float(default),format="%.3f")
        submitted=st.form_submit_button("Analyze telemetry",type="primary")

if submitted:
    row=pd.DataFrame([vals],columns=FEATURES)
    is_anom=detector.predict(row)[0]==-1
    score=float(detector.decision_function(row)[0])
    probs=clf.predict_proba(row)[0]
    idx=int(np.argmax(probs)); fault=str(clf.classes_[idx]); confidence=float(probs[idx])
    severity="HIGH" if is_anom and confidence>=.70 else ("MEDIUM" if is_anom else "NORMAL")
    st.session_state.result={"anomaly":bool(is_anom),"score":score,"fault":fault,
        "confidence":confidence,"severity":severity,"probs":dict(zip(clf.classes_,probs))}
    st.session_state.values=vals.copy()

tab1,tab2,tab3,tab4=st.tabs(["Live analysis","Dataset explorer","Model evaluation","About"])
with tab1:
    st.subheader("Subsystem health assessment")
    if "result" not in st.session_state:
        st.info("Choose a scenario in the sidebar and click Analyze telemetry.")
    else:
        r=st.session_state.result; v=st.session_state.values
        a,b,c=st.columns(3)
        a.metric("Detected condition","ANOMALY" if r["anomaly"] else "NORMAL")
        b.metric("Predicted fault",DISPLAY[r["fault"]])
        c.metric("Demo alert level",r["severity"])
        st.metric("Classifier confidence",f'{r["confidence"]:.1%}')
        st.caption(f'Isolation Forest decision score: {r["score"]:.5f} (lower means more anomalous).')
        left,right=st.columns(2)
        with left:
            s=pd.DataFrame({"Sensor":list(v.keys()),"Reading":list(v.values())})
            st.plotly_chart(px.bar(s,x="Sensor",y="Reading",title="Sensor readings"),use_container_width=True)
        with right:
            p=pd.DataFrame({"Fault":[DISPLAY[k] for k in r["probs"]],"Probability":list(r["probs"].values())})
            st.plotly_chart(px.bar(p,x="Probability",y="Fault",orientation="h",range_x=[0,1],
                                   title="Fault-class probabilities"),use_container_width=True)
        if r["anomaly"]: st.error("Unusual simulated telemetry detected. Review the readings; the predicted cause is a model estimate.")
        else: st.success("This sample was not flagged as anomalous.")
with tab2:
    st.subheader("Synthetic telemetry dataset")
    counts=df.fault_type.value_counts().rename(index=DISPLAY)
    st.plotly_chart(px.bar(x=counts.index,y=counts.values,labels={"x":"Scenario","y":"Samples"},
                           title="Samples per scenario"),use_container_width=True)
    feature=st.selectbox("Sensor distribution",FEATURES)
    st.plotly_chart(px.histogram(df,x=feature,color="fault_type",barmode="overlay",
                                 opacity=.65),use_container_width=True)
    st.dataframe(df.head(25),use_container_width=True)
    st.download_button("Download synthetic telemetry CSV",df.to_csv(index=False),
        "simulated_avionics_telemetry.csv","text/csv")
with tab3:
    st.subheader("Random Forest evaluation")
    st.caption("Held-out metrics from synthetic data only; these do not demonstrate real-world aviation performance.")
    st.dataframe(pd.DataFrame(report).T.round(3),use_container_width=True)
    cm_df=pd.DataFrame(cm,index=[DISPLAY[x] for x in classes],columns=[DISPLAY[x] for x in classes])
    st.plotly_chart(px.imshow(cm_df,text_auto=True,aspect="auto",title="Confusion matrix",
        labels={"x":"Predicted","y":"Actual","color":"Samples"}),use_container_width=True)
    st.markdown("- **Isolation Forest:** unsupervised outlier detection fitted on nominal synthetic samples.\n- **Random Forest:** supervised classification of five simulated labels.")
with tab4:
    st.subheader("Scope and next steps")
    st.markdown("""
    **Included:** synthetic telemetry generator, Isolation Forest, Random Forest,
    interactive Streamlit dashboard, Plotly charts, metrics and CSV export.

    **Next milestones:** time-series simulation, time-aware validation, XGBoost
    comparison, LSTM autoencoder, SHAP explanations and a separate NASA C-MAPSS
    turbofan degradation / Remaining Useful Life experiment.

    **Data provenance:** this app creates synthetic data. NASA C-MAPSS represents
    simulated turbofan degradation, not avionics telemetry. Keep these datasets
    and claims separate in portfolio documentation.
    """)
