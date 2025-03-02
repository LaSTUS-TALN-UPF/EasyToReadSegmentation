# text analysis features
import os.path

import spacy
import re
import configparser
import pickle
import pandas as pd
global nlp_es

'''
Functions for features 
'''

def is_B_NE(token: spacy.tokens.token) -> int:
    if token.ent_iob_ == 'B':
        return 1
    else:
        return 0


def is_I_NE(token: spacy.tokens.token) -> int:
    if token.ent_iob_ == 'I':
        return 1
    else:
        return 0


def is_O_NE(token: spacy.tokens.token) -> int:
    if token.ent_iob_ == 'O':
        return 1
    else:
        return 0


def is_ADP(token: spacy.tokens.token) -> int:
    if token.pos_ == 'ADP':
        return 1
    else:
        return 0


def is_CCONJ(token: spacy.tokens.token) -> int:
    if token.pos_ == 'CCONJ':
        return 1
    else:
        return 0


def is_NUM(token: spacy.tokens.token) -> int:
    if token.pos_ == 'NUM':
        return 1
    else:
        return 0


def is_NOUN(token: spacy.tokens.token) -> int:
    if token.pos_ == 'NOUN':
        return 1
    else:
        return 0


def is_DET(token: spacy.tokens.token) -> int:
    if token.pos_ == 'DET':
        return 1
    else:
        return 0


def is_ADV(token: spacy.tokens.token) -> int:
    if token.pos_ == 'ADV':
        return 1
    else:
        return 0


def is_ADJ(token: spacy.tokens.token) -> int:
    if token.pos_ == 'ADJ':
        return 1
    else:
        return 0


def is_PROP(token: spacy.tokens.token) -> int:
    if token.pos_ == 'PROP':
        return 1
    else:
        return 0


def is_AUX(token: spacy.tokens.token) -> int:
    if token.pos_ == 'AUX':
        return 1
    else:
        return 0


def is_PRON(token: spacy.tokens.token) -> int:
    if token.pos_ == 'PRON':
        return 1
    else:
        return 0


def is_SCONJ(token: spacy.tokens.token) -> int:
    if token.pos_ == 'SCONJ':
        return 1
    else:
        return 0


def is_VERB(token: spacy.tokens.token) -> int:
    if token.pos_ == 'VERB':
        return 1
    else:
        return 0


def is_PUNCT(token: spacy.tokens.token) -> int:
    if token.pos_ == 'PUNCT':
        return 1
    else:
        return 0


def is_STOP(token: spacy.tokens.token) -> int:
    if token.is_stop:
        return 1
    else:
        return 0


def is_UPPER(token: spacy.tokens.token) -> int:
    if token.is_upper:
        return 1
    else:
        return 0


def is_LOWER(token: spacy.tokens.token) -> int:
    if token.is_lower:
        return 1
    else:
        return 0

func_list = \
    [is_B_NE,is_I_NE,is_O_NE,is_ADP, is_CCONJ, is_NUM, is_NOUN,
     is_DET, is_ADV, is_ADJ,  is_AUX, is_VERB, is_PROP,is_PUNCT,
     is_SCONJ,is_STOP,  is_LOWER,is_UPPER]
final_features=[f.__name__ for f in func_list]
final_features.append('TO_START')
final_features.append('TO_END')
final_features.append('TO_BREAK')
final_features.append('CLASS')

# we take token token _seg_ as pattenr to later search for token token in the de-segmented sentence

seg_pattern = re.compile('(\w+[,.;:-])\s\_seg\_|(\w+\s+\w+)\s\_seg\_|([,.;:-]\s\w+)\s\_seg\_')
#seg_pattern = re.compile('\w+\s+\_seg\_')

# def extract_features(sentence: spacy.tokens.doc.Doc):
def extract_features(token: spacy.tokens.Token):
    features = []
    for f in func_list:
        features.append(f(token))
    return features


# def extract_features(sentence: spacy.tokens.doc.Doc):
#def extract_features(token: spacy.tokens.Token):
#    features = []
#    for f in func_list:
#        features.append(f(token))
#    return features
# get for each token seg noseg classes according to segmentation
def get_seg_class(dico_sentence):
    parsed_sentence=dico_sentence['parsed']
    positions=get_segmented_1(dico_sentence)
    class_sequence=[]
    for token in parsed_sentence:
        if token.i in positions:
            class_sequence.append('seg')
        else:
            class_sequence.append('noseg')
    return class_sequence


def create_feature_vector(test_sentence):
    all_features=[]
    seg_class=get_seg_class(test_sentence)
    sent_len=len(test_sentence['parsed'])
    break_position=-1
    for token in test_sentence['parsed']:
        if break_position==-1:
            distance_to_break=-1
        else:
            distance_to_break=token.i-break_position
        if seg_class[token.i]=='seg':
            break_position=token.i

        extracted=extract_features(token)
        extracted.append(token.i)
        extracted.append(sent_len-token.i-1)
        extracted.append(distance_to_break)
        extracted.append(seg_class[token.i])
        all_features.append(extracted)
    return all_features





def generate_training_file_final(sentences,my_file):
    instance_id=1
   # print(final_features)
    for fn in final_features[:-1]:
        my_file.write(fn)
        my_file.write(",")
    my_file.write(final_features[-1]+"\n")
    for i in range(len(sentences)):
        test_sentence=sentences[i]
        # list of features per token
        sent_features=create_feature_vector(test_sentence)
        for features in sent_features:
            for f in features[:-1]:
                my_file.write(str(f))
                my_file.write(",")
            my_file.write(features[-1]+"\n")
        my_file.flush()

# creates a datastructue for all sentences
# composed of the sentence with _seg_
# without _seg_
# number of _seg_
# ngrams to help locate segment
# the parsed sentence to compute features
def process_file(my_path,nlp_es):
# storing sentence, clean sentence, list with bi-grams
    my_sentences = []
    sentence_dico = {}
    sent_id = 1

    # read lines and check _seg_  extraction
    file = open(my_path, 'r', encoding='utf-8')
    for line in file:
        line = line.strip()
       # print(sent_id, line)

        sentence_dico['id'] = sent_id
        sent_id += 1
        sentence_dico['sentence'] = line
        sentence_dico['unsegmented'] = re.sub('\_seg\_ ', '', line)
        res = seg_pattern.findall(line)
        sentence_dico['count'] = len(res)
        bigrams = extract_bigrams(res)
        sentence_dico['ngrams'] = bigrams
        sentence_dico['parsed'] = nlp_es(sentence_dico['unsegmented'])
        my_sentences.append(sentence_dico)
        sentence_dico = {}
    file.close()
    return my_sentences

# searching for the token with the segmentation marker
def get_segmented_1(dico_sentence):
    positions=[]
    parsed_sent = dico_sentence['parsed']
    bigrams=dico_sentence['ngrams']
    tokens = []
    for token in parsed_sent:
        tokens.append(token.text)
    ngram_dico={}
    for i in range(1,len(tokens)):
        if re.match('[,.;:]',tokens[i]):
            gram=tokens[i-1]+tokens[i]
        else:
            gram=tokens[i-1]+' '+tokens[i]
        if not gram in ngram_dico.keys():
            ngram_dico[gram]=i
    #print(ngram_dico)
    for bigram in bigrams:
        if bigram in ngram_dico.keys():
            positions.append(ngram_dico[bigram])
    unique_positions = []
    for position in positions:
        if not position in unique_positions:
            unique_positions.append(position)
    return unique_positions

def extract_bigrams(a_list):
    #print(a_list)
    bigrams=[]
    for (x,y,z) in a_list:
        if x != '':
            bigrams.append(x)
        elif y != '':
            bigrams.append(y)
        else:
            bigrams.append(z)
    return bigrams


# initialize the nlp model for Spanish
def init_nlp_model(model):
    #global nlp_es
    nlp_es = spacy.load(model)
    return nlp_es

def create_data(config_file):
    config = configparser.ConfigParser()
    config.read(config_file)
    input_file=config['data']['input_file']
    try:
        open(input_file)
    except OSError:
        raise RuntimeError(input_file+" does not exist!")
    output_file=config['data']['output_file']
    nlp_model=config['model']['es']
    nlp_es=init_nlp_model(nlp_model)
    my_sentences = process_file(input_file, nlp_es)
    my_out_file = open(output_file, encoding='utf-8', mode='w')
    generate_training_file_final(my_sentences, my_out_file)
    my_out_file.close()


def analyse_sentences(config_file):
    config = configparser.ConfigParser()
    config.read(config_file)
    input_file=config['data_analysis']['input_file']
    try:
        open(input_file)
    except OSError:
        raise RuntimeError(input_file+" does not exist!")
    output_file=config['data_analysis']['analysis_file']
    nlp_model=config['model']['es']
    nlp_es=init_nlp_model(nlp_model)
    my_sentences = process_file(input_file, nlp_es)
    with open(output_file,"wb") as f:
        pickle.dump(my_sentences,f)
    f.close()

def sentence_stats(config_file):
    config = configparser.ConfigParser()
    config.read(config_file)
    my_file = config['data_analysis']['analysis_file']
    with open(my_file, 'rb') as f:
        sentences=pickle.load(f)
    total_sentences=len(sentences)
    token_count=0
    for sentence in sentences:
        parsed=sentence['parsed']
        sent_len=len(parsed)
        token_count +=sent_len
        print(sent_len)
    print(my_file)
    print(total_sentences)
    print(token_count)

def segment_stats(config_file):
    config = configparser.ConfigParser()
    config.read(config_file)
    my_file = config['data_analysis']['analysis_file']
    with open(my_file, 'rb') as f:
        sentences=pickle.load(f)
    total_sentences=len(sentences)
    seg_count=0
    for sentence in sentences:
        segs=sentence['count']
        seg_count +=segs
        print(segs)
    print(my_file)
    print(total_sentences)
    print(seg_count)

def token_stats(config_file):
    config = configparser.ConfigParser()
    config.read(config_file)
    training_file=config['statistics']['train']
    test_file = config['statistics']['test']
    dev_file = config['statistics']['dev']
    try:
        open(training_file)
    except OSError:
        raise RuntimeError(training_file+" does not exist!")
    try:
        open(test_file)
    except OSError:
        raise RuntimeError(test_file + " does not exist!")
    try:
        open(dev_file)
    except OSError:
        raise RuntimeError(dev_file + " does not exist!")

    my_train = pd.read_csv(training_file,
                          sep=',')
    train_seg = my_train[my_train['CLASS'] == 'seg']
    train_noseg = my_train[my_train['CLASS'] == 'noseg']

    my_test = pd.read_csv(test_file,
                           sep=',')
    test_seg = my_test[my_test['CLASS'] == 'seg']
    test_noseg = my_test[my_test['CLASS'] == 'noseg']

    my_dev = pd.read_csv(dev_file,
                           sep=',')
    dev_seg = my_dev[my_dev['CLASS'] == 'seg']
    dev_noseg = my_dev[my_dev['CLASS'] == 'noseg']

    print("train\t"+str(len(train_seg))+"\t"+str(len(train_noseg)))
    print("test\t" + str(len(test_seg)) + "\t" + str(len(test_noseg)))
    print("dev\t" + str(len(dev_seg)) + "\t" + str(len(dev_noseg)))


if __name__ == "__main__":
   #create_data('C:\work-selection\projects\iDEM-HE-PROJECT\Research\E2R-segmentation\configs\generate_analysis_files.config')
   #analyse_sentences('C:\work-selection\projects\iDEM-HE-PROJECT\Research\E2R-segmentation\configs\generate_analysis_files.config')
   #sentence_stats('C:\work-selection\projects\iDEM-HE-PROJECT\Research\E2R-segmentation\configs\generate_analysis_files.config')
   #segment_stats('C:\work-selection\projects\iDEM-HE-PROJECT\Research\E2R-segmentation\configs\generate_analysis_files.config')
   token_stats('C:\work-selection\projects\iDEM-HE-PROJECT\Research\E2R-segmentation\configs\generate_analysis_files.config')