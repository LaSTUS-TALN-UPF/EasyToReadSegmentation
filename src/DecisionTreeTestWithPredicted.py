# test a decision tree segmenter for Spanish
# using predicted class for computing token feature
import pandas as pd
import sklearn
from sklearn import tree
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.feature_extraction.text import TfidfTransformer, CountVectorizer, HashingVectorizer
from sklearn.model_selection import train_test_split
from sklearn import metrics
import spacy
import pickle
import CreateData
global nlp_es
import configparser




# use real featires on the fly to classify
def create_feature_vector_predicted(test_sentence,classifier:  sklearn.tree.DecisionTreeClassifier):
    predicted_segments = []
    seg_class = CreateData.get_seg_class(test_sentence)
    sent_len = len(test_sentence['parsed'])
    break_position = -1
    for token in test_sentence['parsed']:
        if break_position == -1:
            distance_to_break = -1
        else:
            distance_to_break = token.i - break_position



        extracted = CreateData.extract_features(token)
        extracted.append(token.i)
        extracted.append(sent_len - token.i - 1)
        extracted.append(distance_to_break)

        # predict using extracted
        predicted = classifier.predict([extracted])
        if predicted[0]=='seg':
            break_position=token.i
        predicted_segments.append(predicted[0])
    return predicted_segments

def test_without_gold(config_file):
    config = configparser.ConfigParser()
    config.read(config_file)
    dt_path = config['no_gold']['model']
    data = config['no_gold']['test_data']
    global nlp_es
    nlp_model = config['model']['es']
    nlp_es=CreateData.init_nlp_model(nlp_model)
    classifier = pickle.load(open(dt_path, 'rb'))
    my_sentences = CreateData.process_file(data, nlp_es)
    all_pred = []
    all_gold = []
    for sentence in my_sentences:
        predicted = create_feature_vector_predicted(sentence, classifier)
        gold_segments = CreateData.get_seg_class(sentence)
        all_pred.extend(predicted)
        all_gold.extend(gold_segments)
    # report real performance
    print(metrics.classification_report(all_gold, all_pred))
    print('Confusion matrix')
    print(metrics.confusion_matrix(all_gold, all_pred))

    '''clf = pickle.load(
        open('c:/work-selection/projects/iDEM-HE-PROJECT/Research/E2R-segmentation/Models/DecisionTreeSegmenter.pkl',
             'rb'))
    nlp_es = spacy.load("es_core_news_sm")
    my_path = "C:/work-selection/projects/iDEM-HE-PROJECT/Research/E2R-segmentation/es.test.seg"
    my_sentences = CreateData.process_file(my_path, nlp_es)
    all_pred=[]
    all_gold=[]
    for sentence in my_sentences:
        predicted=create_feature_vector_predicted(sentence,clf)
        gold_segments = CreateData.get_seg_class(sentence)
        all_pred.extend(predicted)
        all_gold.extend(gold_segments)


    print(metrics.classification_report(all_gold, all_pred))
    print('Confusion matrix')
    print(metrics.confusion_matrix(all_gold, all_pred))
    '''

if __name__ == "__main__":
    test_without_gold('C:\work-selection\projects\iDEM-HE-PROJECT\Research\E2R-segmentation\configs\data_transform.config')
