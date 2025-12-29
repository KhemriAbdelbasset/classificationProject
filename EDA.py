import streamlit as st
import pandas as pd
import plotly.express as px
import matplotlib.pyplot as plt





def app () :
    st.title('📊Expolaratory Data Analysis')

    if 'file' in st.session_state :
        st.session_state.clear()

    file = st.file_uploader('Upload a CSV file',type=['csv'])

    if file :
        df = pd.read_csv(file)

        st.session_state['file'] = df

        st.write('### Data Preview')

        st.write(df.head(5))

        st.write('### Descriptive Statistics')

        st.write(df.describe())

        st.write('### Correlation Matrix')

        if st.checkbox('Show Correlation Matrix') :
            corr_mx = df.corr() #use numeric_only argument for when df have different datatypes
            fig_corr = px.imshow(corr_mx,text_auto=True,color_continuous_scale='Viridis')
            st.plotly_chart(fig_corr)



        st.write('### Advanced Visualizations')
        st.text('Select columns for visualizations')
        numeric_cols = df.select_dtypes(include='number').columns #only names of the columns
        if len(numeric_cols) > 1 :
            x_axis = st.selectbox('X Axis',options = numeric_cols)
            y_axis = st.selectbox('Y Axis',options = [col for col in numeric_cols if col !=x_axis]) #so that the Xaxis is not the same as Yaxis
            #y_axis = st.selectbox('Y Axis',options = numeric_cols.drop(x_axis)) #drop so that the Xaxis is not the same as Yaxis
            fig_scatter = px.scatter(df,x=x_axis,y=y_axis,title='Scatter Plot')
            st.plotly_chart(fig_scatter)

        else :
            st.warning('You dont have enough numerical columns to draw a scatter plot')

        st.write('### Data Distribution')
        st.text('Features')

        #target = st.pills('Select target column',options = df.columns)

        feature = st.selectbox('Features', numeric_cols)
        fig_hist , ax = plt.subplots()
        ax.hist(df[feature],bins=20,edgecolor = 'black')
        ax.set_title(f'Histogram of {feature}')
        ax.set_xlabel(feature)
        ax.set_ylabel('Frequency')
        st.pyplot(fig_hist)

if __name__ == '__main__' :
    app()