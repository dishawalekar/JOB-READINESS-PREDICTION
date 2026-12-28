from sklearn.linear_model import LinearRegression
from sklearn.feature_extraction import DictVectorizer
import numpy as np
import pandas as pd

data={
   "skills":[
       ["Python","Mysql"],
       ["Python","SQl","Excle"],
       ["Python","Html","CSS"],
       ["Java","Sql"],
       ["Python","SQL","Power BI","Excle"],
       ["HTML","CSS","JavaScript"],
       ["Python","Machine Learning","SQL"],
       

   ],
     "job_role":[
         "Data Analyst",
         "Data Analyst",
         "Web Dveloper",
         "Software Developer",
         "Data Analyst",
         "Web Dveloper",
         "AI Engineer"
         ],

    "percentage":[45,70,50,55,90,75,95]     

}
df=pd.DataFrame(data) 

feature=[]
for skills,role in zip(df["skills"],df["job_role"]):
    row={f"skill_{skill}":1 for skill in skills}
    row[f"role_{role}"]=1 
    feature.append(row) 
encoder=DictVectorizer()
X=encoder.fit_transform(feature)
y=df["percentage"]

model=LinearRegression()
model.fit(X,y)
print("--------JOB READINESS PREDICTION")
user_skills=input("Enter your skills:")
skills=[s.strip() for s in user_skills.split(",")]

job_role=input("Enter your job role:").strip()

user_data={f"skill_{skill}":1 for skill in skills}
user_data[f"role_{job_role}"]=1 

user_X=encoder.transform([user_data])
prediction=model.predict(user_X)
result=np.clip(prediction[0],0,100)

print("\n------PREDICTION RESULT-----")
print("Skill:",skills)
print("Job Role:",job_role)
print(f"Estimate Job Readiness:{result:2f}%")