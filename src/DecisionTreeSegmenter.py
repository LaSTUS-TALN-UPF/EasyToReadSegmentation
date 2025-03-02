# train a decision tree segmenter for Spanish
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
import pandas as pd
from sklearn import tree


def init_classifier():
    classifier=DecisionTreeClassifier(max_depth=5, random_state=1)
    return classifier

def train_decision_tree(config_file):
    config = configparser.ConfigParser()
    config.read(config_file)
    training_file=config['train']['input_file']
    try:
        open(training_file)
    except OSError:
        raise RuntimeError(training_file+" does not exist!")
    output_path=config['train']['output_model']
    # read data
    my_data = pd.read_csv(training_file,
                          sep=',')
    my_seg = my_data[my_data['CLASS'] == 'seg']
    my_noseg = my_data[my_data['CLASS'] == 'noseg']
    seg_count = len(my_seg)
    # balancing dataset
    my_balanced_noseg = my_noseg.sample(n=seg_count)
    my_balanced_data = pd.concat([my_seg, my_balanced_noseg], axis=0)
    X = my_balanced_data[my_data.columns[:-1]].to_numpy()
    y = my_balanced_data['CLASS']

    X_train, X_test, y_train, y_test = \
        train_test_split(X, y, test_size=0.30, random_state=43)
    # classifier
    classifier = init_classifier()
    classifier.fit(X, y)

    text_rep = tree.export_text(classifier, feature_names=my_data.columns[:-1])
    print(text_rep)
    # test on test data
    predicted = classifier.predict(X_test)
    print(metrics.classification_report(y_test, predicted))
    # print stats
    print('Confusion matrix')
    print(metrics.confusion_matrix(y_test, predicted))
    # save the model
    print('Saving....')
    pickle.dump(classifier, open(output_path, 'wb'))


if __name__ == '__main__':
    train_decision_tree('C:\work-selection\projects\iDEM-HE-PROJECT\Research\E2R-segmentation\configs\data_transform.config')

''''
my_data = pd.read_csv('C:/work-selection/projects/iDEM-HE-PROJECT/Research/E2R-segmentation/nothing_v4.csv',sep=',')

my_seg = my_data[my_data['CLASS']=='seg']
my_noseg = my_data[my_data['CLASS']=='noseg']
seg_count = len(my_seg)
my_balanced_noseg=my_noseg.sample(n=seg_count)
my_balanced_data = pd.concat([my_seg,my_balanced_noseg],axis=0)
X = my_balanced_data[my_data.columns[:-1]].to_numpy()
y = my_balanced_data['CLASS']


X_train, X_test, y_train, y_test =\
    train_test_split(X, y, test_size=0.30, random_state=43)
clf = DecisionTreeClassifier(max_depth = 5, random_state = 1)
# training with all data
clf.fit(X, y)
text_rep = tree.export_text(clf,feature_names=my_data.columns[:-1])
print(text_rep)

predicted = clf.predict(X_test)

print(metrics.classification_report(y_test, predicted))

print('Confusion matrix')
print(metrics.confusion_matrix(y_test, predicted))

print('Saving....')

pickle.dump(clf,open('C:/work-selection/projects/iDEM-HE-PROJECT/Research/E2R-segmentation/Models/DecisionTreeSegmenter.pkl','wb'))
'''
