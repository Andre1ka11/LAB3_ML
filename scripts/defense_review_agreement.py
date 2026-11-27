"""Source-bound comparison of recorded and additional technical C/D ratings."""
import hashlib
import json
from pathlib import Path
import math
from analysis_common import read_json,read_lines,write_json,write_csv,raw_text

FOLDERS={'YandexGPT':'yandex/yandex-v1','Qwen3-4B':'local/qwen3-4b-q4-v1','GigaChat-2':'gigachat/gigachat-2-v1','DeepSeek':'deepseek/deepseek-v1'}
FLAGS=('leakage','test_tuning','train_evaluation','wrong_metric','missing_stratification','missing_seed')


def agreement(pairs):
    n=len(pairs)
    if not n:return {'n':0,'matches':0,'agreement':None,'kappa':None,'kappa_status':'no_pairs'}
    labels=sorted({v for pair in pairs for v in pair})
    matches=sum(a==b for a,b in pairs);po=matches/n
    pe=sum(sum(a==v for a,b in pairs)*sum(b==v for a,b in pairs) for v in labels)/(n*n)
    kappa=(po-pe)/(1-pe) if abs(1-pe)>1e-12 else None
    return {'n':n,'matches':matches,'agreement':po,'kappa':kappa,
            'kappa_status':'defined' if kappa is not None else 'undefined_constant_marginals'}


def compare(root):
    root=Path(root);out=root/'analysis/defense'
    first_path=root/'data/reviews/defense_expert_review.json'
    second_path=root/'data/reviews/defense_technical_review_2.json'
    first=read_json(first_path);second=read_json(second_path)
    assert second['independent_human_rater'] is False and second['blind_to_model'] is False
    a={(r['model'],r['task_id']):r for r in first['ratings'] if r['type'] in 'CD'}
    b={(r['model'],r['task_id']):r for r in second['ratings']}
    expected={(m,f'{kind}{i:02}') for m in FOLDERS for kind,n in [('C',7),('D',8)] for i in range(1,n+1)}
    assert set(a)==set(b)==expected and len(second['ratings'])==60
    tasks={r['id']:r for r in read_lines(root/'data/tasks.jsonl')}
    originals={}
    for model,folder in FOLDERS.items():
        originals.update({(model,r['task_id']):r for r in read_lines(root/'results/models'/folder/'responses.jsonl') if r['stage']=='main' and r['task_id'][0] in 'CD'})
    flat=[];differences=[];applicability=[]
    for key in sorted(expected):
        ra,rb=a[key],b[key];record=originals[key];task=tasks[key[1]]
        for rating in [ra,rb]:
            assert rating['request_id']==record['request_id']
            assert rating['response_sha256']==hashlib.sha256(raw_text(record).encode()).hexdigest()
            assert rating['task_sha256']==hashlib.sha256(json.dumps(task,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
            assert rating['notes'].strip()
        if ra['type']=='C':
            assert ra['score_0_2'] in (0,1,2) and rb['score_0_2'] in (0,1,2)
            values=[('score_0_2',ra['score_0_2'],rb['score_0_2'])]
        else:
            assert set(ra['flags'])==set(rb['flags'])==set(FLAGS)
            values=[(f,ra['flags'][f],rb['flags'][f]) for f in FLAGS]
            assert all(x in (0,1,'N/A') and y in (0,1,'N/A') for f,x,y in values)
        for field,x,y in values:
            numeric=isinstance(x,int) and isinstance(y,int)
            row={'model':key[0],'task_id':key[1],'type':ra['type'],'criterion':field,'first':x,'second':y,
                'numeric_pair':numeric,'same':x==y,'first_notes':ra['notes'],'second_notes':rb['notes']}
            flat.append(row)
            if x!=y:
                (differences if numeric else applicability).append(row)
    c_pairs=lambda model=None:[(a[k]['score_0_2'],b[k]['score_0_2']) for k in sorted(expected) if k[1].startswith('C') and (model is None or k[0]==model)]
    c={'overall':agreement(c_pairs()),'by_model':{m:agreement(c_pairs(m)) for m in FOLDERS}}
    d={}
    for flag in FLAGS:
        selected=[r for r in flat if r['type']=='D' and r['criterion']==flag]
        d[flag]={**agreement([(r['first'],r['second']) for r in selected if r['numeric_pair']]),
            'not_comparable':sum(not r['numeric_pair'] for r in selected),
            'applicability_disagreements':sum(r['first']!=r['second'] and not r['numeric_pair'] for r in selected),
            'by_model':{m:agreement([(r['first'],r['second']) for r in selected if r['numeric_pair'] and r['model']==m]) for m in FOLDERS}}
    means=[]
    for m in FOLDERS:
        rows=[k for k in expected if k[0]==m and k[1].startswith('C')]
        means.append({'model':m,'n_C':7,'first_C_mean':sum(a[k]['score_0_2'] for k in rows)/7,
            'second_C_mean':sum(b[k]['score_0_2'] for k in rows)/7,
            'first_C_full':sum(a[k]['score_0_2']==2 for k in rows),'second_C_full':sum(b[k]['score_0_2']==2 for k in rows)})
    result={'status':'recorded_vs_additional_technical_review','scope':{'C':28,'D':32},
        'independent_blind_team_review_completed':False,'human_expert_count_not_increased':True,
        'meaning':'Comparison of the first recorded rubric review and an additional technical assessment. Not evidence of agreement between two independent blind human experts.',
        'first_review_sha256':hashlib.sha256(first_path.read_bytes()).hexdigest(),
        'second_review_sha256':hashlib.sha256(second_path.read_bytes()).hexdigest(),
        'C':c,'D':d,'C_means':means,'numeric_disagreements':differences,
        'applicability_disagreements':applicability,
        'kappa_policy':'Unweighted Cohen kappa. N/A excluded pairwise for each D flag and counted separately. Constant identical marginals: kappa undefined, report raw agreement. No pooling of six D criteria.',
        'adjudication':'Disagreements preserved; neither first ratings nor the second frozen ratings were changed to increase agreement.'}
    write_json(out/'review_comparison.json',result)
    write_csv(out/'review_comparison.csv',flat)
    write_csv(out/'review_second_summary.csv',means)
    report=['# Сопоставление оценок C/D','',result['meaning'],'',
        f"C: совпали {c['overall']['matches']}/{c['overall']['n']} баллов; Cohen κ={c['overall']['kappa']:.6f}.",'',
        '| Критерий D | Сравнимых пар | Совпадений | κ | Расхождений применимости |','|---|---:|---:|---:|---:|']
    for flag,row in d.items():
        value='не определена' if row['kappa'] is None else f"{row['kappa']:.6f}"
        report.append(f"| {flag} | {row['n']} | {row['matches']} | {value} | {row['applicability_disagreements']} |")
    report+=['','Неопределённая κ при постоянных одинаковых ответах не означает отсутствия совпадений. N/A не превращаются в нули.','',
        '## Численные расхождения','']
    for row in differences:
        report.extend([f"### {row['model']} {row['task_id']} — {row['criterion']}",
            f"Первая оценка: {row['first']}; дополнительная: {row['second']}.",'',
            'Обоснование первой записи: '+row['first_notes'],'',
            'Обоснование дополнительной оценки: '+row['second_notes'],''])
    report+=['## Применимость критериев','']
    for row in applicability:report.append(f"- {row['model']} {row['task_id']}, {row['criterion']}: {row['first']} против {row['second']}.")
    report+=['','Расхождения оставлены для согласования участниками. Состояние независимой слепой проверки не изменено. Исходные ответы и программы не редактировались; новых вызовов и исполнения кода не было.','']
    (root/'docs/review_agreement.md').write_text('\n'.join(report),encoding='utf-8')
    return result


def display_comparison(data):
    import pandas as pd
    from IPython.display import display,HTML
    display(HTML('<h3>Первая запись и дополнительная техническая оценка C/D</h3><p>Это сопоставление двух проверок, а не подтверждение двух независимых слепых экспертов-участников. Первая оценка сохранена; расхождения не исправлены автоматически.</p>'))
    c=[]
    for model,row in [('Все модели',data['C']['overall']),*data['C']['by_model'].items()]:
        c.append({'Модель':model,'Ответов C':row['n'],'Совпало':row['matches'],'Доля совпадений':row['agreement'],'Cohen κ':row['kappa']})
    display(pd.DataFrame(c));display(pd.DataFrame(data['C_means']))
    names={'leakage':'Утечка','test_tuning':'Подбор по test','train_evaluation':'Оценка на train','wrong_metric':'Неверная метрика','missing_stratification':'Нет стратификации','missing_seed':'Нет random_state'}
    display(pd.DataFrame([{'Критерий D':names[k],'Сравнимых пар':v['n'],'Совпало':v['matches'],
        'Доля совпадений':v['agreement'],'Cohen κ':v['kappa'],'N/A исключено':v['not_comparable'],
        'Спорная применимость':v['applicability_disagreements']} for k,v in data['D'].items()]))
    display(HTML('<p>Пустая κ при 100% совпадений означает, что все оценки в обеих колонках одинаковы и поправка на случайное согласие не определена.</p>'))
    for title,key in [('Расхождения численных оценок','numeric_disagreements'),('Различия применимости N/A','applicability_disagreements')]:
        display(HTML('<h4>'+title+'</h4>'))
        if data[key]:display(pd.DataFrame(data[key])[['model','task_id','criterion','first','second','first_notes','second_notes']])
        else:display(HTML('<p>Нет.</p>'))


def augment_notebook(notebook):
    import nbformat as nb
    for cell in notebook.cells:
        if cell.cell_type=='markdown':
            cell.source=cell.source.replace('Kappa будет рассчитана после заполнения обеих форм независимой проверки.',
                'Сопоставление первой записи с дополнительной технической оценкой приведено ниже. Kappa между двумя независимыми слепыми участниками остаётся незаполненной до получения их форм.')
    marker='from defense_review_agreement import compare,display_comparison'
    if not any(marker in c.source for c in notebook.cells if c.cell_type=='code'):
        index=next(i for i,c in enumerate(notebook.cells) if c.cell_type=='code' and 'readable_manual(' in c.source)
        additions=[nb.v4.new_markdown_cell('''### 12.1 Согласованность двух проверок C/D

Первая запись сохранена без изменений. Дополнительно просмотрены все 28 ответов C и 32 программы/исходных ответа D. Оценки и обоснования привязаны к request_id и SHA256 ответа и условия. Дополнительная оценка зафиксирована до просмотра построчных баллов первой записи; модели и общие результаты известны, поэтому слепота не заявляется.

Вторая проверка — техническая, не второй независимый эксперт-человек. Таблицы ниже измеряют совпадение этих двух наборов оценок; требование двух независимых слепых участников этой записью не закрывается. Исходные формы участников не заполнялись автоматически.

Для C сравниваются баллы 0–2 с обычной, невзвешенной Cohen κ. Для D κ считается отдельно по каждому двоичному флагу, только на сопоставимых парах. N/A исключается попарно и показывается отдельно. Если оба проверяющих всем сравнимым ответам поставили 0, доля совпадений равна 100%, но κ не определена: поправка на случайное согласие имеет нулевой знаменатель.

Разногласия сохранены с обоими обоснованиями, баллы не подгонялись для улучшения согласия. Средние баллы второго набора показаны отдельно; основной график C/D и дополнительная оценка 39 задач остаются основанными на первой проверке, без неоговорённого усреднения.'''),
        nb.v4.new_code_cell(marker+"\nwith offline(): review_comparison=compare(ROOT)\ndisplay_comparison(review_comparison)")]
        notebook.cells[index+1:index+1]=additions
    return notebook
