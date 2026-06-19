
# core libraries 
import os
import pandas as pd 
import numpy as np 


# Imputer libraries

from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer


# visualization libraries

import matplotlib.pyplot as plt
import seaborn as sns


# statistics libraries

from scipy import stats
from scipy.stats import shapiro, kstest, skew, kurtosis ,chi2_contingency ,pointbiserialr


#train_split libraries 

from sklearn.model_selection import train_test_split


# ignoring unnecessary warnings 

import warnings
warnings.filterwarnings('ignore')









# visualization style 


#charts background
sns.set_style("whitegrid")

#default chart size
plt.rcParams['figure.figsize']=(12,6)

#fontsize
plt.rcParams['font.size']=10

#Phase One 

#Loading the file in python

script_dir = os.path.dirname(os.path.abspath(__file__))

file_path = os.path.join(script_dir, '../data/raw/diabet.csv')

df = pd.read_csv(file_path)
df.columns=df.columns.str.strip()


#Printing dataset shape
# print("dataset shape",df.shape)


#display correction for rows and columns

# pd.set_option('display.max_columns', None)
# pd.set_option('display.width',None)
# pd.set_option('display.max_colwidth',None)


#different checks on dataset 

# print(df.head(5))

# print(df.tail(5))

# print(df.sample(5))

print(df.columns)

# print(df.dtypes)



#checking for unique values in each column

# print("Pregnancies unique ","\n",df['Pregnancies'].unique())
# print("Glucose unique ","\n",df['Glucose'].unique())
# print(df['DiabetesPedigreeFunction'].describe())
# print(df['Age'].describe())


#checking for null values

# print(df.isnull().sum())
#dataset has no null values initially

#checking for duplicated values

# print(df.duplicated().sum())
#dataset has no duplicated records

# print(df.info())



#checking for descriptive statistics

# print(df.describe())


#target variable distribution checking
#ratio of diabetics to non-diabetics 

# print(df['Outcome'].value_counts(normalize=True)*100)
# Imbalance dataset 





#Phase 2

#imputing nan instead of illogical 0s

cols_with_hidden_nulls=['Glucose','BloodPressure','SkinThickness','Insulin','BMI']
df[cols_with_hidden_nulls]=df[cols_with_hidden_nulls].replace(0,np.nan)

# print(df[cols_with_hidden_nulls].info())


#calculation for null values percentage in each column

# print(df.isnull().sum())
# print(df.isnull().mean()*100)



#null values imputation by MICE

#Outcome column & Feature columns separation 

x=df.drop('Outcome',axis=1)
y=df['Outcome']

# print(f"features shape :{x.shape}")
# print(f"target shape : {y.shape}")


# divide the dataset to 2 parts for train and test 

x_train , x_test , y_train , y_test =train_test_split(
    x , y ,test_size=0.2 , random_state=42 , stratify=y 
)

# Displaying train data before Imputation 

print("="*50)
print("Before Imputation")
print("="*50)

print(f"features shape {x_train.shape}")
print(f"\nmissing values in each column : ")
print(x_train.isnull().sum())
print(f"\nMissing percentage : ")
print((x_train.isnull().mean()*100).round(2))


# extracting possible minimums to avoid negatives and impossible values
min_bounds=np.nanmin(x_train.values , axis=0)

#setting MICE algorithm parameters 

mice_imputer=IterativeImputer(
    max_iter=10,
    random_state=42,
    initial_strategy='median',
    imputation_order='ascending',
    min_value=min_bounds
)

# defining feature columns as input for MICE algorithm 

x_train_imputed=mice_imputer.fit_transform(x_train)
x_test_imputed=mice_imputer.transform(x_test)

#defining min & max to avoid negatives 
# x_train_imputed=np.clip(x_train_imputed,a_min=min_bounds,a_max=None)
# x_test_imputed=np.clip(x_test_imputed ,a_min=min_bounds,a_max=None)


#converting numpy arrays back to pandas dataframe
x_train_imputed_df=pd.DataFrame(x_train_imputed,columns=x.columns)
x_test_imputed_df=pd.DataFrame(x_test_imputed, columns=x.columns)

#Insulin comparison before and after imputation 
print("\n"+"="*50)
print("after Imputation")
print("="*50)
print(f"missing values :{x_train_imputed_df.isnull().sum().sum()}")


print("\n" + "="*50)
print("INSULIN STATISTICS COMPARISON (Train Set)")
print("="*50)
print("BEFORE (WITH NaN) :")
print(x_train['Insulin'].describe())
print("\nAfter (imputed): ")
print(x_train_imputed_df['Insulin'].describe())



#SkinThickness comparison before and after imputation 
print("\n"+"="*50)
print("SKINTHICKNESS COMPARISON (Train Set)")
print("\n"+"="*50)
print("Before with (NaN) :")
print(x_train['SkinThickness'].describe())
print("\nAfter (Imputed) :" )
print(x_train_imputed_df['SkinThickness'].describe())






#merging Outcome & Features 


df_final_train=x_train_imputed_df.copy()
df_final_train['Outcome']=y_train.values

print("\n" + "="*50)
print("FINAL DATASET (Train)")
print("="*50)
print(df_final_train.head(5))
print(f"\nFinal shape : {df_final_train.shape}")
print(f"Missing values : {df_final_train.isnull().sum().sum()}")


#saving cleaned imputed train dataset 

df_final_train.to_csv('diabetes_imputed_train.csv',index=False)
print("\n" + "Cleaned & Prepared train dataset has saved ")


# Phase 3
#univariate analysis 

print("="*50)
print("descriptive statistics for all columns view ")
print("="*50)


#defining a variable to show the table description 
descriptive_stats=(df_final_train.describe())

#Asymmetry criterion and checking for skewness

skewness=df_final_train.skew(numeric_only=True)


#kurtosis check for weighted tail criterion 
kurtosis_check=df_final_train.kurtosis(numeric_only=True)

#adding kurtosis and skewness functions to the descriptive_stats 
descriptive_stats.loc['skewness']=skewness
descriptive_stats.loc['kurtosis_check']=kurtosis_check

print(descriptive_stats.round(3))
print("\n")
print("="*50)
print("distribution charts ")
print("="*50)

#numerical columns extraction and appending them to a list
numeric_cols=df_final_train.select_dtypes(include=[np.number]).columns.tolist()
numeric_cols.remove('Outcome')

#numeric columns without Outcome
n_cols=len(numeric_cols)
#formula to calculate needed rows to draw the chart
n_rows=(n_cols+2) // 3

#Creating a grid for drawing graphs
fig,axes=plt.subplots(n_rows,3 ,figsize=(18,n_rows*4))
#converting a 2 dim grid into a 1 dim list
axes=axes.flatten()


for idx , col in enumerate(numeric_cols):
#drawing histogram with KDE curve
    sns.histplot(data=df_final_train , x=col , kde=True , bins=30,
                 color='steelblue' ,edgecolor='black' , ax=axes[idx])
    
#drawing and calculation for mean line
    mean_val=df_final_train[col].mean()
    axes[idx].axvline(mean_val, color='red',linestyle='--',
                      linewidth=2, label=f'mean : {mean_val :.2f}')
    
#drawing and calculation for mean line

    median_val=df_final_train[col].median()
    axes[idx].axvline(median_val , color='green' , linestyle='--',
                      linewidth=2, label=f'Median : {median_val : .2f}')
    
    
#chart visual setting 
    axes[idx].set_title(f'distribution of {col}' , fontsize = 12 , fontweight ='bold')
    axes[idx].set_xlabel(col,fontsize=10)
    axes[idx].set_ylabel ('Frequency' , fontsize = 10)
    axes[idx].legend(fontsize=9)
    axes[idx].grid(axis='y' , alpha=0.3)



for idx in range (n_cols, len(axes)):
    fig.delaxes(axes[idx])



plt.tight_layout()
plt.savefig('univariate_histograms.png', dpi=300, bbox_inches='tight')
# plt.show()


print("univariate histograms are saved as univariate_histograms.png")



print("="*50)
print("boxplot to recognize outliers ")
print("="*50)



fig , axes =plt.subplots(n_rows, 3, figsize=(18, n_rows * 4))
axes=axes.flatten()



print("boxplot for each variable")

for idx , col in enumerate(numeric_cols):
    sns.boxplot(y=df_final_train[col].dropna(),color='lightcoral' , ax=axes[idx])


    axes[idx].set_title (f'boxplot of {col}' , fontsize=12 , fontweight='bold')
    axes[idx].set_ylabel(col , fontsize=10)
    axes[idx].grid(axis='y' , alpha=0.3)


# for idx in range (n_cols , len (axes)): 
#     fig.delaxes(axes[idx])


plt.tight_layout()
plt.savefig('univariate_boxplots.png' , dpi=300 , bbox_inches='tight')
# plt.show()

print("boxplot chart is saved as :univariate_boxplot.png \n")


print("="*50)
print(" shapiro_wilk test ")
print("\n for normal distribution check  ")

#checking for normality test with Shapiro
from scipy.stats import shapiro


#normality test
normality_results=[]
for col in numeric_cols :
    stat ,p_value =shapiro(df_final_train [col])
    is_normal="Normal " if p_value > 0.05 else "Not normal"
    normality_results.append({
        'variable':col,
        'statistic':round(stat , 4),
        'p_value':round(p_value , 6),
        "Result":is_normal
    }

    )


#converting the list to a dataframe 
normality_def=pd.DataFrame(normality_results)

print(normality_def.to_string(index=False))
print("\n")




print("="*50)
print("univariate analysis is done ")
print("="*50)



print("\n Bivariable analysis")
print("="*50)
print("Variable`s correlations with Outcome ")
print("="*50)

#features correlations with outcome column

correlations=[]
for col in numeric_cols :
    corr , p_value = pointbiserialr(df_final_train['Outcome'],df_final_train[col])
    significance="Meaningful" if p_value < 0.05 else "Meaningless"
    correlations.append({
        'variable':col,
        'correlation':round(corr , 4),
        'p_value': round(p_value , 6),
        'significance':significance 
    })


corr_df = pd.DataFrame(correlations).sort_values('correlation' , ascending=False , key=abs)
print(corr_df.to_string(index=False))




#features correlations matrix

print("="*50)
print("\n Correlation Matrix :")
print("="*50)

correlation_matrix=df_final_train[numeric_cols].corr()
print(correlation_matrix.round(3))


#drawing the heatmap

plt.figure(figsize=(12,10))
mask=np.triu(np.ones_like(correlation_matrix , dtype=bool ,))
sns.heatmap(correlation_matrix , annot=True , fmt='.2f' , cmap='coolwarm',
            center=0 , square=True , linewidths= 1 , cbar_kws={"shrink":0.8} , 
             mask=mask ,vmin=-1 , vmax=1 )


plt.title('Correlation Matrix (Heatmap)' , fontsize=16 , fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig('bivariate_correlation_heatmap.png' , dpi=300 , bbox_inches='tight')
plt.close()
print("\n heatmap is saved as :bivariate_correlation_heatmap.png")


print("="*50)
print("comparison boxplot for each variable based on Outcome : ")
print("="*50)


n_cols=len(numeric_cols)
n_rows=(n_cols+2)// 3
fig , axes = plt.subplots(n_rows, 3 , figsize=(16 , n_rows *4))
axes=axes.flatten()

#drawing a boxplot 

for idx, col in enumerate (numeric_cols ):
    ax=axes[idx]
    data_0=df_final_train[df_final_train["Outcome"]==0][col]
    data_1=df_final_train[df_final_train["Outcome"]==1][col]


    box_plot=ax.boxplot([data_0 , data_1] , labels=['No Diabetes (0)' , "Diabetes (1)"],
                        patch_artist=True, widths= 0.6 ,
                        boxprops=dict(facecolor='lightblue' , edgecolor='steelblue' , linewidth=1.5),
                        medianprops=dict(color='red', linewidth=2),
                        whiskerprops=dict(color='steelblue', linewidth=1.5),
                        capprops=dict(color='steelblue' , linewidth=1.5),
                        flierprops=dict(marker='o' , markerfacecolor= 'orange' , markersize=4 , alpha=0.5))

    ax.set_title(f'{col}' , fontsize=12 , fontweight='bold')
    ax.set_ylabel('Vaule' , fontsize=10 )
    ax.grid(axis='y' , alpha=0.3)

#removing extra subplots

for idx in range (n_cols , len(axes)) : 
    fig.delaxes(axes[idx])


plt.suptitle('Boxplot comparison based on Outcome',
             fontsize=16 , fontweight='bold' , y=1.00)
plt.tight_layout()
plt.savefig('bivariate_boxplot.png' , dpi=300 , bbox_inches='tight')
plt.close()
print("boxpolot is saved as : bivariate_boxplot.png")



#drawing a violin plot

print("="*50)
print("Checking valiable`s distribution by Violin Plot")
print("="*50)

fig,axes=plt.subplots(n_rows, 3 , figsize=(16 , n_rows*4))
axes=axes.flatten()


for idx , col in enumerate (numeric_cols):
    ax=axes[idx]
    sns.violinplot(data=df_final_train , x='Outcome' , y=col , ax=ax ,
                   palette=['lightblue' , 'lightcoral'] , inner='quartile')
    ax.set_title(f'{col}' , fontsize=12 , fontweight='bold')
    ax.set_xlabel('Outcome' , fontsize=10)
    ax.set_ylabel('Value', fontsize=10)
    ax.grid(axis='y' , alpha=0.3)

for idx in range (n_cols, len(axes)):
    fig.delaxes(axes[idx])

plt.suptitle("variable`s distribution by Outcome" , 
             fontsize=16 ,fontweight='bold', y=1.00)
plt.tight_layout()
plt.savefig('bivariate_violinplots.png')
plt.close()
print("file is saved as : bivariate_violinplots.png")



# Phase 4


print("="*50)
print("Feature Creation :")
print("="*50)

#Defining a replacement variable for data integrity and reversibility
df_featured=df_final_train

#defining bounds and labels for BMI

bmi_bins=[0,18.5,25,30,float('inf')]
bmi_labels=['Underweight', 'Normal' , 'Overweight' , 'Obese']


#applying categories on BMI column
df_featured['BMI_Category']=pd.cut(df_featured['BMI'],bins=bmi_bins , labels=bmi_labels , right=False)


#defining bounds and labels for age column 
age_bins=[21,35,50,float('inf')]
age_labels=["Young_Adult" , "Middle_Aged" , "Senior"]


#applying categories on age column
df_featured['Age_Category']=pd.cut(df_featured['Age'],bins=age_bins,labels=age_labels,right=False)


#displaying first 10 rows to confirm performance validation
print(df_featured[['Age' , 'Age_Category' , 'BMI' , 'BMI_Category']].head(10))

#numeric columns with continuous values are not being categorized because the accuracy will be decreased and some of their information will be lost


#controlling outlier values
#creating an empty dictionary to save bounds
capping_bounds={}

for col in numeric_cols:
    #calculating the first (25th) and third (75th) quartiles
    Q1=df_featured[col].quantile(0.25)
    Q3=df_featured[col].quantile(0.75)

    #IQR calculation
    IQR=Q3 - Q1

    #defining minimun and maximum bounds
    lower_bound=Q1 - 1.5 *IQR
    upper_bound=Q3 + 1.5 *IQR

    #saving calculated bounds in dictionary
    capping_bounds[col]={'Lower':lower_bound , 'Upper':upper_bound}
    #applying calculated bounds
    df_featured[col]=df_featured[col].clip(lower=lower_bound, upper=upper_bound)

#displaying the maximum value for columns with the most outlier rate
print("="*50)
print("Max values after capping :")
#to varify performance , values like 600 or 700 are not expected to be displayed
print(df_featured[['Insulin','DiabetesPedigreeFunction']].max())

print("="*50)
print("Capping Performance Quality Confirmed ")
print("="*50)


#correcting severe skewness and establishing symmetry in the distribution 
#saving columns name with the most skewness 
skewed_cols=['Insulin' , 'DiabetesPedigreeFunction','Age','Pregnancies']


#creating a dictionary to compare before and after skewness conversion 
skewness_comparison=pd.DataFrame({
    'Before_log':df_featured[skewed_cols].skew()
})
#applying logarithmic transformation 
#using log1p to avoid mathematical 0 errors
for col in skewed_cols:
    df_featured[col]=np.log1p(df_featured[col])

#recording skewness after conversion and display comparison 

skewness_comparison['After_log']=df_featured[skewed_cols].skew()

print("="*50)
print("Data symmetric condition : ")
print(skewness_comparison)


#Feature scaling 

from sklearn.preprocessing import StandardScaler


#defining columns to scale (discrete numbers)
cols_to_scale=["Pregnancies", "Glucose" , "BloodPressure", "SkinThickness" , 
               "Insulin" , "BMI" , "DiabetesPedigreeFunction" , "Age"]

#creating an instance of scaler class

scalar=StandardScaler()
#applying on the train data
df_featured[cols_to_scale]=scalar.fit_transform(df_featured[cols_to_scale])

print("Checking data condition after Standardization (mean must be 0 and std 1 )")

print(df_featured[cols_to_scale].describe().round(3).loc[['mean','std']])




#Phase 5

#encoding application on the categorized data
#dtype=int would apply a binary datatype on the answers
#using drop_first=True to avoid collinearity and dummy variable trap

df_encoded=pd.get_dummies(df_featured,columns=['BMI_Category' , 'Age_Category'],drop_first=True ,dtype=int)


#separating the feature matrix X and the target vector y
X_train_matrix=df_encoded.drop('Outcome',axis=1)
y_train_matrix=df_encoded['Outcome']

#displaying matrix status to confirm correct operation
print("="*50)
print("Attributes Matrix shape :",X_train_matrix.shape)
print("="*50)
print("\n Final columns list prepared for model : ")
print("="*50)
print(X_train_matrix.columns.tolist())
print("="*50)
print("\n 3 first rows of X_train_matrix : ")
print("="*50)
print(X_train_matrix.head(3))


# Logistic Regression

print("="*50)
print("Logistic Regression : ")
print("="*50)

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report , confusion_matrix


#creating an instance of logistic regression model
#using random state parameter for result repeatability 

log_reg_model=LogisticRegression(class_weight='balanced' , random_state=42)

#model training (The process of learning and calculating weights)
log_reg_model.fit(X_train_matrix ,y_train_matrix)


#first test on the train dataframe
y_train_pred_lr=log_reg_model.predict(X_train_matrix)

#displaying model performance report on training data
print("Logistic Regression Performance (Training dataframe )")
print(classification_report(y_train_matrix,y_train_pred_lr))


#Random Forest 

from sklearn.ensemble import RandomForestClassifier

print("="*50)
print("Random Forest : ")
print("="*50)

#defining model and parameters
#n_estimators=100 number of parallel decision trees
#depth=5 applying depth limitation to avoid overfitting

rf_model=RandomForestClassifier(
    n_estimators=100,
    max_depth=5,
    class_weight='balanced_subsample',
    random_state=42
)

#training model with parallel processing and decision tree 
rf_model.fit(X_train_matrix,y_train_matrix)

#extracting predictions on the training matrix for benchmarking
y_train_pred_rf=rf_model.predict(X_train_matrix)

#producing performance evaluation matrix
print("Random Forest performance (Training dataframe ) :")
print(classification_report(y_train_matrix,y_train_pred_rf))





#Phase 6

#final evaluation on unseen data

print("="*50)
print("Test set Processing & Evaluation : ")
print("="*50)


#getting the previously imputed data by MICE
df_test_featured=x_test_imputed_df.copy()

#defining categorical features (same as training data)
df_test_featured['BMI_Category']=pd.cut(df_test_featured['BMI'],bins=bmi_bins,labels=bmi_labels,right=False)
df_test_featured['Age_Category']=pd.cut(df_test_featured['Age'],bins=age_bins,labels=age_labels,right=False)


#applying outlier bounds (capping)
for col in numeric_cols:
    lower_bound=capping_bounds[col]['Lower']
    upper_bound=capping_bounds[col]['Upper']
    df_test_featured[col]=df_test_featured[col].clip(lower=lower_bound,upper=upper_bound)

#applying logarithmic transformation
for col in skewed_cols:
    df_test_featured[col]=np.log1p(df_test_featured[col])

#features are scaled by using transformation in order to prevent data leakage 
df_test_featured[cols_to_scale]=scalar.transform(df_test_featured[cols_to_scale])

#encoding categorical variables 
df_test_encoded=pd.get_dummies(df_test_featured, columns=['BMI_Category' , 'Age_Category'],drop_first=True,dtype=int)

#test and check for matching dimensions of the test and training matrix to prevent dimensional errors
X_test_matrix=df_test_encoded.reindex(columns=X_train_matrix.columns ,fill_value=0)
y_test_matrix=y_test




#models prediction 

#linear model prediction(Logistic Regression)
y_test_pred_lr=log_reg_model.predict(X_test_matrix)

#complex model prediction (Random Forest)
y_test_pred_rf=rf_model.predict(X_test_matrix)


#displaying the linear model prediction result
print("\n","="*50)
print("Logistic Regression Performance (Test Data) :")
print("="*50)

print(classification_report(y_test_matrix , y_test_pred_lr))


#displaying the complex model prediction result 
print("\n","="*50)
print("Random Forest Performance (Test Data) :")
print("="*50)

print(classification_report(y_test_matrix , y_test_pred_rf))



# ROC/AUC
from sklearn.metrics import roc_curve , auc

#probability extraction instead of definitive predictions 0 & 1
y_test_probs_lr=log_reg_model.predict_proba(X_test_matrix)[: , 1]


#curve points calculation (false positive (FP) and true positive (TP) at different thresholds)
fpr , tpr , tresholds=roc_curve(y_test_matrix , y_test_probs_lr)

#calculating the area under the AUC curve using the integration method 
roc_auc=auc(fpr,tpr)

#ROC chart 

plt.figure(figsize=(8,6))
plt.plot(fpr,tpr,color='steelblue',lw=2,label=f'Logistic Regression(AUC={roc_auc:.3f})')
plt.plot([0,1],[0,1], color='red',lw=2,linestyle='--',label='Random Guess(AUC=0.500)')
plt.xlim([0.0 , 1.0])
plt.ylim([0.0 , 1.05])
plt.xlabel('False Positive Rate(1 - Specificity)', fontsize=12,fontweight='bold')
plt.ylabel('True Positive Rate (Sensitivity / Recall )', fontsize=12 , fontweight='bold')
plt.title('Receiver Operating Characteristic (ROC) Curve', fontsize=12 , fontweight='bold')
plt.legend(loc="lower right", fontsize=10)
plt.grid(alpha=0.3)
plt.savefig('roc_curve_logistic_regression.png', dpi=300 , bbox_inches='tight')
plt.show()

print(f"ROC AUC Score calculated successfully : {roc_auc:.3f}")



#explainable AI

import shap

print("="*50)
print("Explainable AI & Feature Importance : ")
print("="*50)

#structural coefficients extraction for the Logistic Regression model 
#these coefficients show how strongly each variable can affect diabetes probability 
feature_importance=pd.DataFrame({
    'Feature':X_train_matrix.columns,
    'Coefficient':log_reg_model.coef_[0]

})
feature_importance=feature_importance.sort_values(by='Coefficient', key=abs , ascending=False)
print("\nLogistic Regression Coefficient (Global Importance) : ")
print(feature_importance.to_string(index=False))

#SHAP analysis based on game theory 
print("\nCalculating SHAP values ")

#using linear explainer due to the linear nature of the model

explainer=shap.LinearExplainer(log_reg_model , X_train_matrix)
shap_values=explainer.shap_values(X_test_matrix)


#drawing SHAP summary chart
plt.figure(figsize=(10,8))
shap.summary_plot(shap_values,X_test_matrix , feature_names=X_test_matrix.columns, show=False)
plt.title('SHAP Summary plot - Feature Impact on Diabetes Prediction ' , fontsize=14, fontweight='bold' , pad=20)
plt.tight_layout()
plt.savefig('shap_summary_plot.png', dpi=300 , bbox_inches='tight')
plt.show()

print("\nSHAP Summary Plot has been saved as 'shap_summary_plot.png' .")


#filtering ineffective features and compile the final model
print("="*50)
print("Feature Elimination & Refined model : ")
print("="*50)

#defining a list of features without computational signal 
features_to_drop=['SkinThickness' , 'BloodPressure' ,'BMI_Category_Overweight','Age_Category_Middle_Aged' ]

#removing noise variables from the train & test matrix
X_train_refined=X_train_matrix.drop(columns=features_to_drop)
X_test_refined=X_test_matrix.drop(columns=features_to_drop)

#compiling the model for the second time (on the filtered matrix)
final_lr_model=LogisticRegression(class_weight='balanced', random_state=42)
final_lr_model.fit(X_train_refined , y_train_matrix)

#new predictions extraction out of the filtered test matrix
y_test_pred_final=final_lr_model.predict(X_test_refined)
y_test_probs_final=final_lr_model.predict_proba(X_test_refined)[:,1]


#recalculating the integral of the area under the AUC curve to prove the stability of the system 

fpr_final , tpr_final , _ =roc_curve(y_test_matrix , y_test_probs_final)
roc_auc_final=auc(fpr_final , tpr_final)


#Printing the evaluation matrix and resolution index

print("\nRefined Logistic Regression Performance (TEST DATA):")
print(classification_report(y_test_matrix, y_test_pred_final))
print(f"Final Model ROC AUC Score: {roc_auc_final:.3f}")

print("\n==================================================")
print("Feature Space reduced from {} to {} dimensions.".format(X_train_matrix.shape[1], X_train_refined.shape[1]))




# Phase 7

#creating a fact table for the predictions 
fact_predictions=X_test_refined.copy()
fact_predictions.insert(0 , 'Patient_ID' , range(1 , len(fact_predictions)+1))

#extraction of the probabilities connected to the sigmoid function and real labels
#local impact values calculation using Linear explainer
fact_predictions['Actual_Outcome']=y_test_matrix.values
fact_predictions['Predicted_Probability']=final_lr_model.predict_proba(X_test_refined)[:,1]

#fact table creation for SHAP values
#local impact values calculation using Linear explainer
final_explainer=shap.LinearExplainer(final_lr_model,X_train_refined)
shap_matrix=final_explainer.shap_values(X_test_refined)

shap_df=pd.DataFrame(shap_matrix , columns=X_test_refined.columns)
shap_df.insert(0,'Patient_ID',range(1,len(shap_df)+1))

#unpivoting horizontal wide SHAP matrix to vertical standard for Power Query
fact_shap_local=pd.melt(
    shap_df,
    id_vars=['Patient_ID'],
    var_name='Feature_Name',
    value_name='SHAP_Value'
)
               

#creating a dimension table for macro coefficients 
dim_global_coefficients=pd.DataFrame({
    'Feature_Name':X_train_refined.columns,
    'Coefficient':final_lr_model.coef_[0]
})

#extracting optimized files in CSV format
fact_predictions.to_csv('Fact_Predictions.csv', index=False)
fact_shap_local.to_csv('Fact_SHAP_local.csv',index=False)
dim_global_coefficients.to_csv('dim_global_coefficients.csv',index=False)


print("="*50)
print("PowerBI Star Schema tables exported seccessfully : " )
print("="*50)
print("_fact_predictions.csv(Shape : {})".format(fact_predictions.shape))
print("_fact_shap_local.csv (Shape : {})".format(fact_shap_local.shape))
print("_dim_global_coefficients.csv(Shape :{})".format(dim_global_coefficients.shape))



#we need to have access to the patients real data in Power BI 
#creating a dimension table to record the real biological patients values

dim_patient_metrics=x_test_imputed_df.copy()

#creating a Patient ID column (same as predictions table)
dim_patient_metrics.insert(0 , 'Patient_ID', range(1 , len(dim_patient_metrics)+1))

#saving the created file without additional index
dim_patient_metrics.to_csv('dim_patient_metrics.csv' , index=False)

print("Unscaled biologocal test metrics exported successfully : ")
print("Shape :{}".format(dim_patient_metrics.shape))



