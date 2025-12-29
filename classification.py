import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay



def app () :

    #df = pd.read_csv('../diabetes_workshop/data/raw/diabetes.csv')


    st.title('✅ Classification')

    if 'file' in st.session_state :
        df = st.session_state['file']


        st.write('Data loaded for classification')

        #st.write(df)
        #or
        st.dataframe(df.head(5))



        target_column = df.columns[-1]

        st.markdown(f""" 
            <div style="background-color: rgb(249, 249, 249); border-radius: 10px; padding: 10px; text-align: center; margin-bottom: 20px;"> 
                <h3 style="color: rgb(0, 120, 212)"> Target Column: <span style="font-weight: bold;">{target_column}</span> </h3>
            </div>
            """, unsafe_allow_html=True)



        x= df.drop(columns=target_column)
        y = df[target_column]


        size = st.slider('Test Size(as %)',min_value = 10, max_value=35,value =20) / 100
        x_train, x_test, y_train, y_test = train_test_split(x,y,test_size=size,random_state=42)



        model = st.selectbox('Choose Model',options = ['Logistic Regression','Decision Tree','Random Forest','K-Nearest Neighbor'])



        if model == 'Logistic Regression' :
            clf = LogisticRegression()

        elif model == 'Decision Tree' :
            criterion = st.radio('Type of Criterion',['gini','entropy'])
            depth = st.slider('Max Depth',min_value = 5,max_value=20,value=5)
            samples_leaf=st.slider('Minimum Samples leaf',min_value = 10,max_value = 50,value = 20)
            clf = DecisionTreeClassifier(criterion=criterion,max_depth=depth,min_samples_leaf=samples_leaf)

        elif model == 'Random Forest' :
            trees = st.slider('Number of estimators',min_value = 10,max_value=100,value=10,step=5)
            depth = st.slider('Max Depth',min_value = 2,max_value=20,value=10)
            clf = RandomForestClassifier(n_estimators=trees,max_depth=depth)

        else :
            k=st.slider('Number of neighbors',min_value=2,max_value=20,value=5)
            metric = st.selectbox('Metric',['euclidean','manhattan','minkowski'])
            p=2
            if metric == 'minkowski' :
                p = st.slider ('Power paramater for the minkowski metric',min_value=3,max_value=5,value=3)
            clf = KNeighborsClassifier(n_neighbors=k,metric=metric,p=p)

        if st.button("Train Model") :
            clf.fit(x_train,y_train)
            y_pred = clf.predict(x_test)

            tab1, tab2 = st.tabs(['Metrics','Confusion Matrix'])
            with tab1 :
                st.write('### Performance Metrics')
                report = classification_report(y_test,y_pred,output_dict=True)
                report_df=pd.DataFrame(report).transpose()
                st.write(report_df.style.format(precision=2))

            with tab2 :
                st.write('### Confusion Matrix')
                conf_mtx = confusion_matrix(y_test,y_pred)
                display=ConfusionMatrixDisplay(conf_mtx,display_labels=clf.classes_)
                fig , axe = plt.subplots()
                display.plot(ax =axe,cmap='Blues',colorbar=False)
                st.pyplot(fig)
    else :
        st.write('No data found. Please upload a file on the EDA page first.')

if __name__ == '__main__' :
    app()