# -*- coding: utf-8 -*-
"""Сравнительный датасет к статье: рассказы, две экспертные разметки, их сверка, ответы шести конфигураций, оценка.

  python src/build_dataset.py --out data/comparative_dataset.xlsx

Формулы пересчитываются при открытии книги в Excel или LibreOffice.
"""
import re,collections,argparse,pandas as pd,evaluate as E
from openpyxl import Workbook
from openpyxl.styles import Font,PatternFill,Alignment,Border,Side
from openpyxl.utils import get_column_letter as CL
ap=argparse.ArgumentParser(); ap.add_argument('--out',default='data/comparative_dataset.xlsx'); OUT=ap.parse_args().out
SPK='data/speakers_raw.csv'
mp=pd.read_csv('data/scode_map.csv',encoding='utf-8-sig'); keep=list(mp.file_name); f2s=dict(zip(mp.file_name,mp.Scode))
gold=E.load_gold_v1('data/characters_table.xlsx'); STORIES=pd.read_csv('data/stories.csv',encoding='utf-8-sig').set_index('Scode')
T=pd.read_excel('results/tables.xlsx',sheet_name=None); ev=pd.read_excel('results/evaluation.xlsx',sheet_name=None)
res=pd.read_excel('data/model_answers.xlsx',sheet_name=None)
MODELS=[('yc-deepseek-think','DeepSeek с рассуждением'),('yc-deepseek-nothink','DeepSeek без рассуждения'),('yc-yandexgpt-5.1','YandexGPT 5.1 Pro'),('qwen3.8-27b','Qwen3.8-27B'),('gigachat-2-max','GigaChat 2 Max'),('gpt-oss-120b','gpt-oss-120b')]
PN={'P0':'P0','P1':'P1','P1fs':'P1 с примерами','P2':'P2'}
ord_=sorted(f2s.items(),key=lambda x:x[1])
ws_info={}
wb=Workbook(); wb.remove(wb.active)
HF=PatternFill('solid',fgColor='1F4E79'); th=Side(style='thin',color='D9D9D9')
def sheet(name,head,rows,widths,note=None,fmt=None):
    ws=wb.create_sheet(name); r0=1
    if note: ws.cell(1,1,note).font=Font(name='Arial',size=10,italic=True,color='595959'); r0=2
    for j,h in enumerate(head,1):
        c=ws.cell(r0,j,h); c.font=Font(name='Arial',size=10,bold=True,color='FFFFFF'); c.fill=HF; c.alignment=Alignment(wrap_text=True,vertical='center')
    for i,row in enumerate(rows,r0+1):
        for j,v in enumerate(row,1):
            if isinstance(v,float) and pd.isna(v): v=None
            if isinstance(v,str) and v[:1] in '=+@' and not (fmt and j in fmt): v="'"+v if False else ' '+v
            c=ws.cell(i,j,v); c.font=Font(name='Arial',size=10); c.alignment=Alignment(vertical='top',wrap_text=isinstance(v,str) and len(v)>25)
            if fmt and j in fmt: c.number_format=fmt[j]
    for j,w in enumerate(widths,1): ws.column_dimensions[CL(j)].width=w
    ws.freeze_panes=ws.cell(r0+1,3 if len(head)>6 else 1); ws.auto_filter.ref=f'A{r0}:{CL(len(head))}{r0+len(rows)}'
    ws.row_dimensions[r0].height=32
    return ws,r0
# --- разметки
SP={}; 
for f,sc in ord_: SP[sc]=E.load_speakers(SPK,sc)
raw_cnt=collections.OrderedDict()
pairs={}; cmp_rows=[]; inT=set(); inS=set()
gen=re.compile(r'^(солдат ?\d|человек \d|голос\d|неизвестн|женщина|один из|мужской голос|строгий голос|насмешливый голос|державший|лежащий|участник)')
named={'маркловский','юхим','лелеша','юшка','тюкалинец','степа','паша','ванька лупоглазый','алеша'}
for f,sc in ord_:
    g=gold[gold.Scode==sc].reset_index(drop=True); gl=[(a,E.name_set(a,b)) for a,b in zip(g['Персонаж'],g['Полное имя'])]; sl=[(s,E.name_set(s)) for s in SP[sc]]
    pr,fn,fp,dup=E.match(gl,sl)
    for gi,pi,s in pr: cmp_rows.append((sc,gl[gi][0],sl[pi][0],SP[sc][sl[pi][0]],g['Главный герой'][gi],'есть в обеих разметках','')); inT.add((sc,sl[pi][0])); inS.add((sc,gi))
    for pi in list(fp)+list(dup):
        n=sl[pi][0]; k=n.split(';')[0]
        t='персонаж назван по имени или прозвищу' if k in named else 'рассказчик или главный герой' if k in('главный герой','автор') else 'безымянный эпизодический голос' if gen.match(k) else 'эпизодическое лицо, названное по роли'
        cmp_rows.append((sc,None,n,SP[sc][n],None,'нет в таблице персонажей',t))
    for gi in fn: cmp_rows.append((sc,gl[gi][0],None,0,g['Главный герой'][gi],'нет реплик в разметке','внесен в таблицу сверх критерия «хотя бы одна реплика» или назван иначе'))
C=pd.DataFrame(cmp_rows); print(C[5].value_counts(), C[C[5]=='нет в таблице персонажей'][6].value_counts())
# --- листы
rr=[]
for f,sc in ord_:
    q=STORIES.loc[sc]; rr.append((sc,q['автор'],q['название'],int(q['год']),q['период'],int(q['слов']),None,None,f))
CON=wb.create_sheet('Содержание')
wsR,_=sheet('Рассказы',['id','Автор','Название рассказа','Год (список Ивановой, 2021)','Период','Слов','Персонажей в таблице','Говорящих в разметке реплик','Файл'],rr,[8,24,44,14,9,9,14,16,46])
for i in range(2,72): wsR.cell(i,7,f"=COUNTIF('Таблица персонажей'!A:A,A{i})"); wsR.cell(i,8,f"=COUNTIF('Разметка реплик'!A:A,A{i})"); [setattr(wsR.cell(i,j),'font',Font(name='Arial',size=10)) for j in(7,8)]
wsR.cell(72,3,'Всего'); [wsR.cell(72,j,f'=SUM({CL(j)}2:{CL(j)}71)') for j in(6,7,8)]; [setattr(wsR.cell(72,j),'font',Font(name='Arial',size=10,bold=True)) for j in range(3,9)]
OC=['Персонаж','Полное имя','Главный герой','Кто он','Профессия общая','Профессия частная','Семейное положение','Характеристика автора','Пол','Возраст','Соц. происхождение','Прочее']
W=[8,24,28,11,34,18,20,16,36,7,12,16,36]
gs=gold.sort_values('Scode',kind='stable'); rows=[]; k=collections.Counter()
for _,r in gs.iterrows():
    sc=r.Scode; rows.append((sc,*[r[c] for c in OC],'да' if (sc,k[sc]) in inS else 'нет')); k[sc]+=1
sheet('Таблица персонажей',['file_id']+OC+['Есть в разметке реплик'],rows,W+[14])
rows=[(sc,n.split(';')[0].strip(),'; '.join(x.strip() for x in n.split(';')[1:] if x.strip()) or None,c,'да' if (sc,n) in inT else 'нет') for f,sc in ord_ for n,c in SP[sc].items()]
sheet('Разметка реплик',['file_id','Говорящий','Другие обозначения','Предложений прямой речи','Есть в таблице персонажей'],rows,[8,38,36,16,18])
od={'нет в таблице персонажей':0,'нет реплик в разметке':1,'есть в обеих разметках':2}
cmp_rows.sort(key=lambda r:(od[r[5]],r[0]))
sheet('Сверка двух разметок',['file_id','В таблице персонажей','В разметке реплик','Предложений прямой речи','Главный герой','Результат','Тип расхождения','Решение авторов'],[r+(None,) for r in cmp_rows],[8,32,34,14,11,26,40,30])
d=pd.read_csv('data/speaker_decisions.csv',encoding='utf-8-sig').fillna('')
sheet('Решения по голосам',['file_id','Обозначение в поле «Кто»','Действие','С кем объединено','Причина'],[tuple(v or None for v in r) for r in d.itertuples(index=False)],[8,30,14,24,60])
SO=ev['Сопоставление']; key=collections.defaultdict(list)
for r in SO.itertuples(index=False):
    if isinstance(r[5],str): key[(r[0],r[1],r[2],r[3],r[5])].append((r[4] if isinstance(r[4],str) else '',r[7]))
P=pd.concat([res[p] for p in('P0','P1','P1fs','P2')]); P=P[P.file_name.isin(keep)&(P.rep==1)]
MC=['Персонаж','Полное имя','Главный герой','Кто он','Профессия','Семейное положение','Характеристика автора','Пол','Возраст','Соц. происхождение','Прочее','Уровень','Речь','Участие','Варианты именования','Цитата','Цитата найдена']
def verdict(f,m,p,ref,n):
    l=key.get((f,m,p,ref,n)); 
    if not l: return None
    e,v=l.pop(0) if len(l)>1 else l[0]; return e if v=='совпадение' else {'лишний (FP)':'— нет','дубль':'— дубль'}.get(v,v)
bl=0
for m,nm in MODELS:
    q=P[P.model==m].copy(); q['s']=q.file_name.map(f2s); q['o']=q.prompt.map({'P0':0,'P1':1,'P1fs':2,'P2':3}); q=q.sort_values(['s','o'],kind='stable'); rows=[]
    for r in q.to_dict('records'):
        n=r['Персонаж']
        if not isinstance(n,str): bl+=1; continue
        rows.append((r['s'],PN[r['prompt']],*[r[c] for c in MC],verdict(r['file_name'],m,r['prompt'],'v1',n),verdict(r['file_name'],m,r['prompt'],'P1v2',n) if r['prompt'] in('P1','P1fs') else None))
    sheet(nm,['file_id','Промпт']+MC+['Соответствие в таблице персонажей','Соответствие в разметке реплик (P1)'],rows,[8,14,24,26,11,34,20,16,30,7,12,16,32,14,12,16,28,44,10,28,28])
    print(nm,len(rows))
print('пустых строк опущено',bl)
# --- оценка: по рассказам + сводка формулами
ps=ev['По рассказам']; ps=ps[~ps.prompt.str.contains('говорящие')]; nm=dict(MODELS); rf={'v1':'таблица персонажей','P1v2':'разметка реплик'}
ps=ps.assign(o=ps.prompt.map({'P0':0,'P1':1,'P1fs':2,'P2':3})).sort_values(['эталон','model','o','Scode'])
sheet('Оценка по рассказам',['file_id','Период','Модель','Промпт','Разметка для сравнения','Персонажей в разметке','Найдено моделью','Совпало','Лишних (включая дубли)','Пропущено','Из них дублей'],
 [(r.Scode,{1:'I',2:'II',3:'III'}[int(r['период'])],nm[r.model],PN[r['prompt']],rf[r['эталон']],r['эталон_n'],r['модель_n'],r.TP,r.FP,r.FN,r['дубли']) for _,r in ps.iterrows()],[8,9,26,16,22,14,12,10,12,12,10])
n=len(ps)+1; rows=[]; i=2
for ref in('разметка реплик','таблица персонажей'):
    for m,name in MODELS:
        for p in ('P1','P1 с примерами') if ref=='разметка реплик' else ('P0','P1','P1 с примерами','P2'):
            if not ((ps.model==m)&(ps.prompt.map(PN)==p)).any(): continue
            i+=1; S=lambda c:f"SUMIFS('Оценка по рассказам'!${c}$2:${c}${n},'Оценка по рассказам'!$C$2:$C${n},$B{i},'Оценка по рассказам'!$D$2:$D${n},$C{i},'Оценка по рассказам'!$E$2:$E${n},$A{i})"
            cn=f"COUNTIFS('Оценка по рассказам'!$C$2:$C${n},$B{i},'Оценка по рассказам'!$D$2:$D${n},$C{i},'Оценка по рассказам'!$E$2:$E${n},$A{i})"
            t=T['3б Говорящие (P1v2)' if ref=='разметка реплик' else '3а Все участники (v1)']; M={'yc-deepseek-think':'DeepSeek V4.1 Flash (с рассужд.)','yc-deepseek-nothink':'DeepSeek V4.1 Flash (без рассужд.)'}
            ci=t[(t['модель']==M.get(m,name))&(t['промпт'].map(PN)==p)]['F1 95% ДИ'].iloc[0]
            rows.append((ref,name,p,'='+cn,'='+S('H'),'='+S('I'),'='+S('J'),f'=E{i}/(E{i}+F{i})',f'=E{i}/(E{i}+G{i})',f'=2*H{i}*I{i}/(H{i}+I{i})',ci))
sheet('Сводка оценки',['Разметка для сравнения','Модель','Промпт','Рассказов','Совпало','Лишних','Пропущено','Точность','Полнота','F1','95% доверительный интервал F1'],rows,[22,26,16,11,10,10,11,10,10,10,20],
 note='Точность, полнота и F1 считаются формулами по листу «Оценка по рассказам»; доверительный интервал получен бутстрепом по рассказам (2000 выборок) и внесен числом.',fmt={4:'0',5:'0',6:'0',7:'0',8:'0.00',9:'0.00',10:'0.00'})
# --- содержание
L=[('Сравнительный датасет к статье «В поисках героя: сравнение LLM- и экспертной разметки литературных персонажей»',None),(None,None),('Лист','Что в нем'),
('Рассказы','70 рассказов выборки: автор, название, год, период, объем; число персонажей в каждой разметке (формулы)'),
('Таблица персонажей','Экспертная разметка 1: таблица персонажей проекта, нормализованная О.Ю. Ивановой (354 персонажа)'),
('Разметка реплик','Экспертная разметка 2: говорящие из поля «Кто» в предложениях типа «Р» (378 говорящих)'),
('Сверка двух разметок','Все совпадения и расхождения двух разметок; столбец «Решение авторов» оставлен пустым для ручной проверки'),
('Решения по голосам','Какие групповые голоса исключены и какие обозначения объединены (вручную, по контексту)'),
('DeepSeek с рассуждением … gpt-oss-120b','Ответы шести конфигураций: по строке на персонажа, все промпты; два последних столбца – с кем персонаж сопоставлен'),
('Сводка оценки','Точность, полнота, F1 (формулы)'),('Оценка по рассказам','Исходные подсчеты для сводки'),(None,None),
('Обозначения',None),('P0','критерий отбора персонажей не задан'),('P1','говорящие персонажи (хотя бы одна реплика или мысль в форме прямой речи)'),('P2','участники сюжета'),('P1 с примерами','критерий P1 и два разобранных примера; модели сервиса Groq (Qwen, gpt-oss) не запускались'),
('Пол','м, ж'),('Возраст (таблица)','д – до 12 лет, п – 12–16, м – 17–25, з – 26–45, с – старше 45; «з» ставилось и при отсутствии сведений'),('н','неизвестно'),('Семейное положение (таблица)','ж – женат или замужем, о – не находится в отношениях, в – вдовец или вдова, д – ребенок или подросток, н – не указано'),
('— нет / — дубль','в столбцах соответствия: персонажа нет в разметке / персонаж уже назван другой строкой'),
('Отказы','YandexGPT не ответил на 12 рассказах (хотя бы в одном промпте), GigaChat – на одном: строк по ним нет')]
for i,(a,b) in enumerate(L,1):
    for j,v in ((1,a),(2,b)):
        c=CON.cell(i,j,v); c.font=Font(name='Arial',size=12 if i==1 else 10,bold=i in(1,3,13) or (j==1 and i>3)); c.alignment=Alignment(vertical='top',wrap_text=j==2)
    if a in wb.sheetnames: CON.cell(i,1).hyperlink=f"#'{a}'!A1"
CON.column_dimensions['A'].width=42; CON.column_dimensions['B'].width=100
order=['Содержание','Рассказы','Таблица персонажей','Разметка реплик','Сверка двух разметок','Решения по голосам']+[b for _,b in MODELS]+['Сводка оценки','Оценка по рассказам']
wb._sheets=[wb[s] for s in order]; wb.active=0
wb.save(OUT); print('->',OUT)
