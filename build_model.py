import json,glob,shutil,os,pandas as pd
from pbixray import PBIXRay
from sklearn.linear_model import LogisticRegression as LR
from sklearn.model_selection import cross_val_predict,StratifiedKFold
from sklearn.metrics import roc_auc_score
d=PBIXRay('/mnt/user-data/uploads/Customer_Risk_Analysis.pbix').get_table('Churn').drop(columns='Tenure(in years)')
d.TotalCharges=d.TotalCharges.fillna(0)
X=pd.get_dummies(d.drop(columns=['customerID','Churn']),drop_first=True).astype(float);X=(X-X.mean())/X.std();y=d.Churn=='Yes'
p=cross_val_predict(LR(max_iter=3000),X,y,cv=StratifiedKFold(5,shuffle=True,random_state=1),method='predict_proba')[:,1]
print('AUC',roc_auc_score(y,p))
d['ChurnProbability']=p.round(4)
R='/tmp/out/ChurnProject';S=R+'/Churn.SemanticModel/definition';P=R+'/Churn.Report'
shutil.rmtree('/tmp/out',ignore_errors=True);os.makedirs(S+'/tables')
shutil.copytree('p/Report/definition',P+'/definition');shutil.copytree('p/Report/StaticResources',P+'/StaticResources')
def w(f,x):open(f,'w',encoding='utf-8').write(x if isinstance(x,str) else json.dumps(x,ensure_ascii=False))
d.to_csv(R+'/churn_data.csv',index=False)
w(R+'/Churn.pbip',{"version":"1.0","artifacts":[{"report":{"path":"Churn.Report"}}]})
w(P+'/definition.pbir',{"version":"4.0","datasetReference":{"byPath":{"path":"../Churn.SemanticModel"}}})
w(R+'/Churn.SemanticModel/definition.pbism',{"version":"4.0","settings":{}})
w(S+'/database.tmdl','database\n\tcompatibilityLevel: 1567\n')
w(S+'/model.tmdl',"model Model\n\tculture: en-US\n\tdefaultPowerBIDataSourceVersion: powerBI_V3\n\nref table Churn\nref table 'Switch %'\n")
T='table Churn\n'
def meas(n,e,f='0.0%'):
    global T;T+=f"\n\tmeasure '{n}' = {e}\n\t\tformatString: {f}\n"
def share(col,val='Yes',extra=''):
    return f'DIVIDE(CALCULATE(COUNTROWS(Churn), Churn[{col}]="{val}", Churn[Churn]="Yes"), CALCULATE(COUNTROWS(Churn), Churn[Churn]="Yes"{extra}), 0)'
meas('Senior Citizen','DIVIDE(CALCULATE(COUNTROWS(Churn), Churn[SeniorCitizen]=1, Churn[Churn]="Yes"), CALCULATE(COUNTROWS(Churn), Churn[Churn]="Yes"), 0)')
for n,c in [('% of partner','Partner'),('% of Dependents','Dependents'),('% Tech Support','TechSupport'),('% Streaming TV','StreamingTV'),('% Streaming Movies','StreamingMovies'),('% Phone Service','PhoneService'),('% Online Sec','OnlineSecurity'),('% Online Backup','OnlineBackup'),('% Device Protection','DeviceProtection')]:meas(n,share(c))
for v in['Yes','No']:meas(f'% {v}-Multiple Lines',share('MultipleLines',v,', Churn[MultipleLines]<>"No phone service"'))
meas('% Churn Rate','DIVIDE(CALCULATE(COUNTROWS(Churn), Churn[Churn]="Yes"), COUNTROWS(Churn), 0)')
meas('Est Monthly Revenue Retained',"CALCULATE(SUM(Churn[MonthlyCharges]), ALL(Churn), Churn[Contract]=\"Month-to-month\", Churn[Churn]=\"No\") * SELECTEDVALUE('Switch %'[Switch %], 20) / 100 * (CALCULATE([% Churn Rate], ALL(Churn), Churn[Contract]=\"Month-to-month\") - CALCULATE([% Churn Rate], ALL(Churn), Churn[Contract]=\"One year\"))",'#,0')
ints=['SeniorCitizen','tenure','numAdminTickets','numTechTickets'];nums=['MonthlyCharges','TotalCharges','ChurnProbability']
types=[]
for c in d.columns:
    t='int64' if c in ints else 'double' if c in nums else 'string'
    T+=f"\n\tcolumn {c}\n\t\tdataType: {t}\n\t\tsourceColumn: {c}\n"+("\t\tformatString: 0.0%\n" if c=='ChurnProbability' else '')
    types.append('{"%s", %s}'%(c,{'int64':'Int64.Type','double':'type number','string':'type text'}[t]))
T+="\n\tcolumn 'Tenure(in years)' = SWITCH(TRUE(), Churn[tenure]<=12, \"<1 Year\", Churn[tenure]<=24, \"<2 Year\", Churn[tenure]<=36, \"<3 Year\", Churn[tenure]<=48, \"<4 Year\", Churn[tenure]<=60, \"<5 Year\", \"<6 Year\")\n\t\tdataType: string\n"
T+="\n\tcolumn 'Risk Score' = IF(Churn[Contract]=\"Month-to-month\",35,0) + IF(Churn[tenure]<=12,25,0) + IF(Churn[InternetService]=\"Fiber optic\",15,0) + IF(Churn[PaymentMethod]=\"Electronic check\",15,0) + IF(Churn[TechSupport]=\"No\",5,0) + IF(Churn[OnlineSecurity]=\"No\",5,0)\n\t\tdataType: int64\n"
T+=('\n\tpartition Churn = m\n\t\tmode: import\n\t\tsource =\n\t\t\t\tlet\n\t\t\t\t    Source = Csv.Document(File.Contents(DataFile), [Delimiter=",", Encoding=65001]),\n\t\t\t\t    Headers = Table.PromoteHeaders(Source),\n\t\t\t\t    Typed = Table.TransformColumnTypes(Headers, {'+', '.join(types)+'}, "en-US")\n\t\t\t\tin\n\t\t\t\t    Typed\n')
import zlib,base64
co=zlib.compressobj(9,zlib.DEFLATED,-15);raw=open(R+'/churn_data.csv','rb').read()
b=base64.b64encode(co.compress(raw)+co.flush()).decode()
assert zlib.decompress(base64.b64decode(b),-15)==raw
T=T.replace('File.Contents(DataFile)','Binary.Decompress(Binary.FromText("'+b+'", BinaryEncoding.Base64), Compression.Deflate)')
w(S+'/tables/Churn.tmdl',T)
w(S+'/tables/Switch %.tmdl',"table 'Switch %'\n\n\tcolumn 'Switch %'\n\t\tdataType: int64\n\t\tisNameInferred\n\t\tsourceColumn: [Value]\n\n\tpartition 'Switch %' = calculated\n\t\tmode: import\n\t\tsource = GENERATESERIES(0, 50, 5)\n")
D=P+'/definition/pages';V='https://developer.microsoft.com/json-schemas/fabric/item/report/definition/visualContainer/2.13.0/schema.json'
def para(lines):return [{"properties":{"paragraphs":[{"textRuns":[{"value":l}]} for l in lines]}}]
ins=["26.5% of customers (1,869 of 7,043) have churned. Their monthly charges total about 139K, 30.5% of all monthly charges.","Month-to-month customers churn at 42.7%, against 11.3% on one-year and 2.8% on two-year contracts.","Month-to-month customers in their first year are the biggest hotspot: 1,994 customers with 51.4% churn.","Electronic check users churn at 45.3% and fibre optic users at 41.9%.","Internet customers without Tech Support churn at 41.6%, against 15.2% with it.","Senior citizens churn more: 41.7% against 23.6% for others.","These are associations in the data and do not prove cause."]
mail=["Subject: Customer Risk Analysis Dashboard - Power BI & DAX Insights","","Hello Partha Sir,","I appreciate the opportunity to work on this project. I analysed the customer churn dataset and built an interactive Power BI dashboard. Please let me know your feedback.","","Insights:"]+ins+["","Suggestions:","Offer incentives for month-to-month customers to move to longer contracts.","Contact high-risk active customers early, using the Risk Targets page.","Trial bundling Tech Support and Online Security with fibre plans.","","Thank you for your time.","Best regards,","Sagnik Mukherjee"]
for f in glob.glob(D+'/*/visuals/*/visual.json'):
    s=open(f,encoding='utf-8').read().replace('PAPERLSS','PAPERLESS').replace("'Years of Contract'","'Churn by Tenure'").replace('YEARLY CHARGES','TOTAL CHARGES').replace('Yearly Charges','Total Charges')
    j=json.loads(s);v=j.get('visual',{})
    if v.get('visualType')=='textbox':
        o=v['objects']['general'][0]['properties'];t=' '.join(r['value'] for q in o['paragraphs'] for r in q['textRuns'])
        if 'Partha' in t:o['paragraphs']=para(mail)[0]['properties']['paragraphs']
        elif 'High-risk' in t:o['paragraphs']=para([x for l in ins for x in(l,'')])[0]['properties']['paragraphs']
    w(f,j)
def col(c,t='Churn',k='Column'):return {"field":{k:{"Expression":{"SourceRef":{"Entity":t}},"Property":c}},"queryRef":f"{t}.{c}","nativeQueryRef":c}
def page(name,title,vis):
    os.makedirs(f'{D}/{name}/visuals')
    w(f'{D}/{name}/page.json',{"$schema":"https://developer.microsoft.com/json-schemas/fabric/item/report/definition/page/2.1.0/schema.json","name":name,"displayName":title,"displayOption":"FitToPage","height":720,"width":1280})
    for i,(typ,pos,roles,extra) in enumerate(vis):
        n=f'{name}v{i}';x,y,wd,h=pos;v={"visualType":typ}
        if roles:v["query"]={"queryState":{r:{"projections":c} for r,c in roles.items()}}
        v.update(extra.get('v',{}));j={"$schema":V,"name":n,"position":{"x":x,"y":y,"width":wd,"height":h,"z":i,"tabOrder":i},"visual":v}
        if 'f' in extra:j["filterConfig"]=extra['f']
        os.makedirs(f'{D}/{name}/visuals/{n}');w(f'{D}/{name}/visuals/{n}/visual.json',j)
    m=json.load(open(D+'/pages.json'));m['pageOrder'].insert(len(m['pageOrder'])-2,name);w(D+'/pages.json',m)
def title(s):return {"v":{"objects":{"general":para([s])}}}
flt={"filters":[{"name":"activeOnly","field":col('Churn')['field'],"type":"Categorical","filter":{"Version":2,"From":[{"Name":"c","Entity":"Churn","Type":0}],"Where":[{"Condition":{"In":{"Expressions":[{"Column":{"Expression":{"SourceRef":{"Source":"c"}},"Property":"Churn"}}],"Values":[[{"Literal":{"Value":"'No'"}}]]}}}]}}]}
tbl=[col(c) for c in ['customerID','ChurnProbability','Risk Score','Contract','tenure','InternetService','PaymentMethod','MonthlyCharges']]
sortp={"f":flt}
page('RiskTargets','Risk Targets',[('textbox',(20,10,900,40),None,title('Active customers to contact (click ChurnProbability to sort)')),('tableEx',(20,60,930,640),{"Values":tbl},sortp),('slicer',(970,60,290,120),{"Values":[col('Switch %','Switch %')]},{}),('card',(970,200,290,140),{"Values":[col('Est Monthly Revenue Retained',k='Measure')]},{}),('textbox',(970,360,290,200),None,title('Estimate only. Choose one Switch % value (default 20): the share of active month-to-month customers moving to one-year plans. Assumes they then churn like current one-year customers.'))])
why=[col(c) for c in ['Contract','tenure','InternetService','PaymentMethod','TechSupport','OnlineSecurity','SeniorCitizen']]
page('WhyChurn','Why Customers Churn',[('keyDriversVisual',(20,20,620,680),{"Target":[col('Churn')],"ExplainBy":why},{}),('decompositionTreeVisual',(660,20,600,680),{"Analyze":[col('% Churn Rate',k='Measure')],"ExplainBy":why},{})])
w(R+'/README.txt','Open Churn.pbip, then click Refresh. The data is stored inside the project, so no file path is needed.\nChurnProbability: 5-fold out-of-fold logistic regression, computed once in Python.\nRisk Score: hand-chosen weights, 0-100.\n')
shutil.copy('m.py',R+'/build_model.py')
shutil.make_archive('/mnt/user-data/outputs/ChurnProject','zip','/tmp/out','ChurnProject')
