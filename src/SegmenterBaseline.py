# baseline segmenters based on POS or chunk size
# finds on training data the most frequent POS for segmentation
# finds on training data the most frequent chunk size for segmentation
import spacy
from sklearn import metrics

import CreateData
import configparser
import pickle

global nlp_es

# segments based on chunk size
def segment_by_size(my_sentence,chunk_size):
    predicted=[]
    gold=[]
    segmented_classes = CreateData.get_seg_class(my_sentence)
    parsed=my_sentence['parsed']
    segments=[]
    if chunk_size < 1:
        return []
    else:
        current_size = 1
        for token in parsed:
            if current_size < chunk_size:
               # print(token.text,' => ','noseg', ' ( ',segmented_classes[token.i],' )')
                current_size += 1
                predicted.append('noseg')
                gold.append(segmented_classes[token.i])
            else:
               # print(token.text, ' => ', 'seg', ' ( ',segmented_classes[token.i],' )')
                current_size = 1
                predicted.append('seg')
                gold.append(segmented_classes[token.i])
    return predicted,gold

# segments based on most probable pos tag
def segment_by_POS(my_sentence,pos_tag):
    predicted=[]
    gold=[]
    segmented_classes = CreateData.get_seg_class(my_sentence)
    parsed=my_sentence['parsed']


    for token in parsed:
        # print(token.pos_)
        if token.pos_ == pos_tag:
            # print(token.text,' => ','seg', ' ( ',segmented_classes[token.i],' )')

            predicted.append('seg')
            gold.append(segmented_classes[token.i])
        else:
            # print(token.text, ' => ', 'noseg', ' ( ',segmented_classes[token.i],' )')

            predicted.append('noseg')
            gold.append(segmented_classes[token.i])
    return predicted,gold


def bes_pos_tag(config_file):
    config = configparser.ConfigParser()
    config.read(config_file)
    training_data = config['data_analysis']['analysis_file']
    with open(training_data, 'rb') as f:
        sentences = pickle.load(f)
    seg_predictor={}
    noseg_predictor={}

    for sentence in sentences:
        #print(sentence['sentence'])
        parsed=sentence['parsed']
        seg_tags=CreateData.get_seg_class(sentence)
        #print(seg_tags)
        for token in parsed:
            if seg_tags[token.i] == 'seg':
                if token.pos_ in seg_predictor.keys():
                    seg_count=seg_predictor[token.pos_]
                else:
                    seg_count=0
                seg_count +=1
                seg_predictor[token.pos_]=seg_count
            else:
                if token.pos_ in noseg_predictor.keys():
                    noseg_count = noseg_predictor[token.pos_]
                else:
                    noseg_count = 0
                noseg_count += 1
                noseg_predictor[token.pos_] = noseg_count
    seg_sorted = {k: v for k, v in sorted(seg_predictor.items(), key=lambda item: item[1], reverse=True)}
    noseg_sorted = {k: v for k, v in sorted(noseg_predictor.items(), key=lambda item: item[1], reverse=True)}
    for pos in seg_sorted.keys():
        if pos in noseg_sorted.keys():
            seg_count=seg_sorted[pos]
            noseg_count=noseg_sorted[pos]
            score=seg_count/noseg_count
            print(pos,score)
    print(seg_sorted)
    print(noseg_sorted)

def chunk_count_segs(config_file):
    config = configparser.ConfigParser()
    config.read(config_file)
    training_data = config['data_analysis']['analysis_file']
    with open(training_data, 'rb') as f:
        sentences = pickle.load(f)
    positions=[]
    dico_chunks={}
    for sentence in sentences:
        print(sentence)
        positions=CreateData.get_segmented_1(sentence)
        print(positions)
        if len(positions)>=1:
            position=positions[0]
            chunk_size=position+1
            if chunk_size in dico_chunks.keys():
                chunk_count=dico_chunks[chunk_size]
            else:
                chunk_count=0
            chunk_count +=1
            dico_chunks[chunk_size]=chunk_count
            #print(chunk_size)
            for pos in positions[1:]:
                chunk_size=pos-position
                if chunk_size <= 0:
                    res=input("<Q>")
                    if res  == "Q":
                        break
                #print(chunk_size)
                if chunk_size in dico_chunks.keys():
                    chunk_count = dico_chunks[chunk_size]
                else:
                    chunk_count = 0
                chunk_count += 1
                dico_chunks[chunk_size] = chunk_count
                position=pos
    dico_chunks_sorted={k:v for k, v in sorted(dico_chunks.items(), key=lambda item: item[1], reverse=True)}
    print(dico_chunks_sorted)

def check_chunk_segs(config_file):
    config = configparser.ConfigParser()
    config.read(config_file)
    training_data = config['data_analysis']['analysis_file']
    with open(training_data, 'rb') as f:
        sentences = pickle.load(f)
    test_sentence=sentences[94]
    print(test_sentence)
    print(CreateData.get_seg_class(test_sentence))
    print(CreateData.get_segmented_1(test_sentence))
    print(test_sentence['ngrams'])




def main(config_file):
    config = configparser.ConfigParser()
    config.read(config_file)
    training_data = config['data_analysis']['analysis_file']
    with open(training_data, 'rb') as f:
        my_sentences = pickle.load(f)


    # best segment size
    best_size = 8  # tokens
    # best POS tag
    best_pos_tag = 'ADJ'  # adjective
    all_pred=[]
    all_gold=[]
    for sentence in my_sentences:
        predicted, gold = segment_by_size(sentence,best_size)
        #predicted, gold = segment_by_POS(sentence, best_pos_tag)
        all_pred.extend(predicted)
        all_gold.extend(gold)

    print(metrics.classification_report(all_gold,all_pred))
    print('Confusion matrix')
    print(metrics.confusion_matrix(all_gold, all_pred))

if __name__ == "__main__":
    main('C:\work-selection\projects\iDEM-HE-PROJECT\Research\E2R-segmentation\configs\generate_analysis_files.config')
    #chunk_count_segs('C:\work-selection\projects\iDEM-HE-PROJECT\Research\E2R-segmentation\configs\generate_analysis_files.config')
    #check_chunk_segs('C:\work-selection\projects\iDEM-HE-PROJECT\Research\E2R-segmentation\configs\generate_analysis_files.config')
    #bes_pos_tag('C:\work-selection\projects\iDEM-HE-PROJECT\Research\E2R-segmentation\configs\generate_analysis_files.config')
    #chunk_count_segs('C:\work-selection\projects\iDEM-HE-PROJECT\Research\E2R-segmentation\configs\generate_analysis_files.config')