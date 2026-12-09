import json,html,csv,time
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[1];out=ROOT/'outputs/pins_identity'
baseline=json.loads((out/'baseline_report.json').read_text());anon=json.loads((out/'anonymous_report.json').read_text());rows=json.loads((out/'anonymous_predictions.json').read_text(encoding='utf-8'))
canvas=Image.new('RGB',(1280,990),'white');draw=ImageDraw.Draw(canvas);font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',14)
body=[]
for i,r in enumerate(rows):
 d=ROOT/'outputs/pins_falco30'/f"{i:04d}_{r['sample_id']}";x=i%5*256;y=i//5*165
 for j,name in enumerate(['original','anonymized']):
  p=d/(name+'.png')
  if p.exists():canvas.paste(Image.open(p).resize((128,128)),(x+j*128,y+32))
 draw.text((x+3,y+5),r['sample_id']+' 原图 / 匿名图',font=font,fill='black')
 esc=lambda v:html.escape(str(v))
 body.append('<tr><td>'+esc(r['sample_id'])+'</td><td>'+esc(r['true_identity'])+'</td><td>'+esc(r.get('original_prediction'))+'</td><td>'+esc(r.get('anonymous_prediction'))+'</td><td>'+esc(r.get('anonymous_correct'))+'</td><td><a href="../pins_falco30/'+f"{i:04d}_{r['sample_id']}"+'/comparison.png">对比图片</a></td></tr>')
canvas.save(out/'PINS_CONTACT_SHEET.png')
page='<meta charset="utf-8"><title>Pins 身份分类评估</title><style>body{font:16px system-ui;line-height:1.8;max-width:1280px;margin:30px auto}td,th{border:1px solid #ccc;padding:8px}table{border-collapse:collapse}img{max-width:100%}</style><h1>Pins镜像子集：身份分类结果</h1>'
page+=f'<p>105类分类器：1574张有效训练图；525张保留测试图，正确{baseline["test_correct"]}张，原图准确率 <b>{baseline["accuracy_all_planned_test"]:.2%}</b>。</p>'
page+=f'<p>从测试集预选30人各1张进行FALCO处理。有效配对{anon["valid_pairs"]}/30；同一配对子集原图正确{anon["original_correct_on_paired_subset"]}张，准确率{anon["original_accuracy_on_paired_subset"]:.2%}；匿名后仍被识别为原身份{anon["anonymous_original_identity_correct"]}张，比例<b>{anon["anonymous_original_identity_accuracy"]:.2%}</b>。</p>'
page+='<p>分类器为独立SFace特征+本地训练LinearSVC，未使用FALCO内置ArcFace分类。无完全相同文件跨训练/测试；近似重复未审计。公开镜像共105类17534图，本次只抽取2100图，未与失效的Kaggle原包逐文件比对。预训练网络可能见过这些公众人物，本实验不是未见身份泛化测试。</p><p>小样本，不是全量Pins成绩，也不能与队友不同划分直接排名。匿名图识别率低只说明当前分类器更难认出原身份，不是绝对隐私保证；不等于表情得到保留。此批是新增Pins测试，不是此前的CelebA-HQ30张。</p><img src="PINS_CONTACT_SHEET.png"><table><tr><th>样本</th><th>真实身份</th><th>原图预测</th><th>匿名图预测</th><th>仍识别原身份</th><th>图片</th></tr>'+''.join(body)+'</table>'
(out/'REPORT.html').write_text(page,encoding='utf-8')
with (out/'核心统计.csv').open('w',newline='',encoding='utf-8-sig') as f:
 w=csv.writer(f);w.writerow(['指标','结果']);w.writerows([['分类器身份数',105],['原图测试数',525],['原图正确数',baseline['test_correct']],['原图准确率',baseline['accuracy_all_planned_test']],['匿名化配对样本数',anon['valid_pairs']],['配对原图准确率',anon['original_accuracy_on_paired_subset']],['匿名后原身份识别率',anon['anonymous_original_identity_accuracy']],['完全相同文件跨训练测试数',0]])
print('Saved identity report')
