from search import *
questions=['"Shapley" "layer pruning" transformer layer importance BERT','Shapley "pruning" synergistic interactions block pruning transformer layers','"layer pruning" interaction effects joint layer pruning transformer non additive','"layer pruning" "recovery" layer selection after fine tuning marginal contribution','"pruning" BERT "interaction" Transformer layers ablation Shapley importance NLP','"pruning" "layer restoration" transformer recover model accuracy','"layer pruning" "interaction" compensation language models per sample error','"pruning" "repair" activation patching pruning language models layer pruning','"pruning" "recoverability" data selection adaptive recovery distillation "pruning"','"distillation" "treatment effect" sample selection teacher student counterfactual benefit','"distillation" "utility" sample teacher student gradient matching selection']
if __name__=='__main__':
 import search
 search.cache=p/'mechanisms';search.cache.mkdir(exist_ok=True)
 with concurrent.futures.ThreadPoolExecutor(4) as pool:list(pool.map(fetch,[('m'+str(i),'mechanism',q) for i,q in enumerate(questions)]))

