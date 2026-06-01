import pandas as pd
import time
from nltk import ngrams
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
import re
from sklearn.feature_selection import SelectPercentile
from sklearn.metrics import classification_report
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.model_selection import GridSearchCV
from sklearn.utils import resample
data = pd.read_excel(r'D:\Data-Science+Machine-Learning\Practice-3(NLP)\final_project (1).ods', engine='odf', dtype=str)

def filter_location(location):
    result = re.findall(r",\s[A-Z]{2}$", location)
    if len(result) != 0:
        return result[0][2:]
    else:
        return location


# print(data['career_level'].value_counts())
data.dropna(axis=0, inplace=True)
data['location'] = data['location'].apply(filter_location)

target = 'career_level'
x = data.drop(target, axis=1)
y = data[target]
# print(y.value_counts())
# print("--------------")
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=100, stratify=y)

# Pure pandas/sklearn oversampling on the training set only
train_df = x_train.copy()
train_df[target] = y_train.values
max_count = train_df[target].value_counts().max()
oversampled_parts = []
for cls, group in train_df.groupby(target):
    oversampled_parts.append(
        resample(
            group,
            replace=True,
            n_samples=max_count,
            random_state=0,
        )
    )
train_df = pd.concat(oversampled_parts, ignore_index=True)
x_train = train_df.drop(columns=[target])
y_train = train_df[target]
# print("After oversampling:\n", y_train.value_counts())

vectorizer = TfidfVectorizer(stop_words='english', ngram_range=(1, 1))
result = vectorizer.fit_transform(x_train['description'])
# result=pd.DataFrame(result.todense())
# print(vectorizer.vocabulary_)
# print(len(vectorizer.vocabulary_))
# print(result.shape)
# print(len(data["function"].unique()))
# print(len(data["industry"].unique()))
# uni+bi=(6458, 846809)
# uni:(6458, 66674)
# encoder = OneHotEncoder()
# result=encoder.fit_transform(x_train[['location']])
# print(result.shape)
preprocessor = ColumnTransformer(transformers=[
    ("title_ft", TfidfVectorizer(stop_words='english', ngram_range=(1, 1)), "title"),
    ("location_ft", OneHotEncoder(handle_unknown="ignore"), ["location"]),
    ("description_ft", TfidfVectorizer(stop_words='english', ngram_range=(1, 2), min_df=0.01, max_df=0.95),
     "description"),
    # (6458, 7903)
    ("function_ft", OneHotEncoder(handle_unknown="ignore"), ["function"]),
    ("industry_ft", TfidfVectorizer(stop_words='english', ngram_range=(1, 1)), "industry"),
])
classifier = Pipeline(steps=[
    ("preprocessor", preprocessor),  # (6458, 850370)
    # ("feature_selection", SelectKBest(chi2, k=300)),
    ("feature_selection", SelectPercentile(chi2, percentile=5)),
    ('model', RandomForestClassifier(random_state=100, verbose=1))
])
params={
    "model__n_estimators":[100,200,300,400,500,600,700,800,900,1000],
    "model__criterion":["gini","entropy","log_loss"],
    "feature_selection__percentile":[1,5,10,20,30,40,50,60,70,80,90,100]
}
grid_search = GridSearchCV(estimator=classifier, param_grid=params, cv=4, scoring="recall_weighted", verbose=3, n_jobs=5)
start_time = time.time()
grid_search.fit(x_train, y_train)
y_predicted = grid_search.predict(x_test)
print(f"Training time: {time.time() - start_time:.2f} seconds")
print(classification_report(y_test, y_predicted))
# 850k feature
#  precision    recall  f1-score   support
#
#                         bereichsleiter       0.44      0.02      0.04       192
#          director_business_unit_leader       1.00      0.07      0.13        14
#                    manager_team_leader       0.63      0.55      0.59       534
# managing_director_small_medium_company       0.00      0.00      0.00         1
#   senior_specialist_or_project_manager       0.72      0.95      0.82       868
#                             specialist       0.00      0.00      0.00         6
#
#                               accuracy                           0.70      1615
#                              macro avg       0.47      0.27      0.26      1615
#                           weighted avg       0.66      0.70      0.64      1615
# min_df,max_df(8k)
# precision    recall  f1-score   support
#
#                         bereichsleiter       0.54      0.04      0.07       192
#          director_business_unit_leader       1.00      0.07      0.13        14
#                    manager_team_leader       0.63      0.68      0.66       534
# managing_director_small_medium_company       0.00      0.00      0.00         1
#   senior_specialist_or_project_manager       0.79      0.93      0.86       868
#                             specialist       0.00      0.00      0.00         6
#
#                               accuracy                           0.73      1615
#                              macro avg       0.49      0.29      0.29      1615
#                           weighted avg       0.71      0.73      0.69      1615
##min_df,max_df without selectkbest(800)
# precision    recall  f1-score   support
#
#                         bereichsleiter       0.57      0.07      0.12       192
#          director_business_unit_leader       1.00      0.07      0.13        14
#                    manager_team_leader       0.63      0.75      0.69       534
# managing_director_small_medium_company       0.00      0.00      0.00         1
#   senior_specialist_or_project_manager       0.84      0.92      0.88       868
#                             specialist       0.00      0.00      0.00         6
#
#                               accuracy                           0.75      1615
#                              macro avg       0.51      0.30      0.30      1615
#                           weighted avg       0.73      0.75      0.71      1615
##min_df,max_df without selectkbest(800)
# precision    recall  f1-score   support
#
#                         bereichsleiter       0.63      0.19      0.29       192
#          director_business_unit_leader       1.00      0.07      0.13        14
#                    manager_team_leader       0.64      0.73      0.68       534
# managing_director_small_medium_company       0.00      0.00      0.00         1
#   senior_specialist_or_project_manager       0.83      0.91      0.87       868
#                             specialist       0.00      0.00      0.00         6
#
#                               accuracy                           0.75      1615
#                              macro avg       0.52      0.32      0.33      1615
#                           weighted avg       0.74      0.75      0.73      1615
##min_df,max_df without selectpercentitle(5%)
# precision    recall  f1-score   support
#
#                         bereichsleiter       0.74      0.16      0.26       192
#          director_business_unit_leader       1.00      0.07      0.13        14
#                    manager_team_leader       0.65      0.76      0.70       534
# managing_director_small_medium_company       0.00      0.00      0.00         1
#   senior_specialist_or_project_manager       0.84      0.92      0.88       868
#                             specialist       0.00      0.00      0.00         6
#
#                               accuracy                           0.77      1615
#                              macro avg       0.54      0.32      0.33      1615
#                           weighted avg       0.76      0.77      0.74      1615
