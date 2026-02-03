import  streamlit as st
import pandas as pd
import joblib

st.title("Personalized Course Recommendation System")
st.write(
    """This app predicts the most suitable course for you based on your skills, interests, academic background, and preferences.
     Simply enter your details, and the model analyzes your profile using machine learning to recommend the best-fit course. 
     It helps you make informed decisions about your future learning path.
    """
)

files=joblib.load("model_2.joblib")

model=files['model']
labels=files['label_encoder']
scaler=files['Scaler']
Inverse=files['inverse']

st.success("Model successfully loaded")

st.header("Enter the details")

with st.form("input_form"):
    Logical_Ability=st.number_input("Logical Ability",0,100,50)
    Problem_Solving_Skill=st.number_input("Problem Solving Skill",0,100,25)
    Creativity=st.number_input("Creativity",0,100,45)
    Communication_Skill=st.number_input("Communication Skill",0,100,30)
    Learning_Speed=st.number_input("Learning Speed",0,100,40)
    Mathematical_Interest=st.number_input("Mathematical Interest",0,100,20)
    Teamwork_Comfort=st.number_input("Teamwork Comfort",0,100,60)
    Previous_Course=st.selectbox("Previous Course",['BSc', 'Diploma', 'BCA', 'BCom', 'BA', 'BTech'])
    Previous_Stream=st.selectbox("Previous Stream",['Physics with Computer Application', 'Computer Science',
       'Computer', 'Accounting and Finance', 'Banking', 'English',
       'History', 'Psychology', 'Taxation', 'EEE', 'Political Science',
       'Electronics', 'Sociology', 'Mechanical', 'ME',
       'Datascience Engineering', 'Civil', 'Maths', 'Mechatronics'])
    Personal_Interest=st.selectbox("Personal Interest",['AI/ML', 'Data', 'Analytics', 'Coding', 'Systems',
       'Software Development', 'Mobile Dev', 'Web Dev', 'Web', 'Design','Robotics'])
    Preferred_Project_Type=st.selectbox("Preferred Project Type",['Research', 'Analytics', 'Dashboards', 'Backend',
       'General Programming', 'Low Level', 'Algorithms',
       'Enterprise Apps', 'Apps', 'Frontend', 'Full Stack', 'Creative',
       'Hardware'])
    Expected_Salary=st.number_input("Expected Salary",0,1000000,200000)

    submitted=st.form_submit_button("Predict")

if submitted:
    input_df=pd.DataFrame([{
        'Logical_Ability':Logical_Ability,
        'Problem_Solving_Skill':Problem_Solving_Skill,
        'Creativity':Creativity,
        'Communication_Skill':Communication_Skill,
        'Learning_Speed':Learning_Speed,
        'Mathematical_Interest':Mathematical_Interest,
        'Teamwork_Comfort':Teamwork_Comfort,
        'Previous_Course':Previous_Course,
        'Previous_Stream':Previous_Stream,
        'Personal_Interest':Personal_Interest,
        'Preferred_Project_Type':Preferred_Project_Type,
        'Expected_Salary':Expected_Salary,
    }])

    for col in input_df.select_dtypes(include='object'):
        if col in labels:
            input_df[col] = labels[col].transform(input_df[col])
        else:
            input_df[col]=-1

    input_df[input_df.columns] = scaler.transform(input_df)

    pred=model.predict(input_df)[0]
    prob=model.predict_proba(input_df)[0]
    final_course = Inverse.inverse_transform([pred])[0]

    st.subheader("Prediction result")

    st.success(f'You are best fit for {final_course}')


