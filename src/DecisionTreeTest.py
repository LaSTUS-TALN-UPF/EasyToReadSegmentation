# test a decision tree segmenter for Spanish
# with GOLD class used for following tokens
import pandas as pd
import sklearn
from sklearn import tree
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.feature_extraction.text import TfidfTransformer, CountVectorizer, HashingVectorizer
from sklearn.model_selection import train_test_split
from sklearn import metrics
import pickle
import configparser



def apply_decision_tree(config_file):
    config = configparser.ConfigParser()
    config.read(config_file)
    model_path=config['test']['model']
    data=config['test']['test_data']
    classifier=pickle.load(open(model_path,'rb'))
    my_data = pd.read_csv(data,
                          sep=',')
    X = my_data[my_data.columns[:-1]].to_numpy()
    y = my_data['CLASS']
    # predict the class
    predicted = classifier.predict(X)
    # report results
    print(metrics.classification_report(y, predicted))
    print('Confusion matrix')
    print(metrics.confusion_matrix(y, predicted))

if __name__ == '__main__':
    apply_decision_tree('C:\work-selection\projects\iDEM-HE-PROJECT\Research\E2R-segmentation\configs\generate_analysis_files.config')

'''clf = pickle.load(open('c:/work-selection/projects/iDEM-HE-PROJECT/Research/E2R-segmentation/Models/DecisionTreeSegmenter.pkl', 'rb'))
my_data = pd.read_csv('C:/work-selection/projects/iDEM-HE-PROJECT/Research/E2R-segmentation/test_data_v3.csv',sep=',')
X = my_data[my_data.columns[:-1]].to_numpy()
y = my_data['CLASS']

predicted = clf.predict(X)
print(metrics.classification_report(y, predicted))
print('Confusion matrix')
print(metrics.confusion_matrix(y, predicted))
'''