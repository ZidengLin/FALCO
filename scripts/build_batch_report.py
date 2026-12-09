from pathlib import Path
import json,html,time
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[1];out=ROOT/'outputs/joint_evaluation'
summary=json.loads((out/'summary.json').read_text(encoding='utf-8'));rows=json.loads((out/'per_image.json').read_text(encoding='utf-8'))
font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',15)
thumb=Image.new('RGB',(1280,6*165),'white');draw=ImageDraw.Draw(thumb)
body=[]
for i,r in enumerate(rows):
 folder=ROOT/r['result_dir'];x=(i%5)*256;y=(i//5)*165
 for j,name in enumerate(['original','anonymized']):
  path=folder/(name+'.png')
  if path.exists():thumb.paste(Image.open(path).resize((128,128)),(x+j*128,y+32))
 draw.text((x+4,y+5),r['sample_id']+' 原图 / 匿名图',font=font,fill='black')
 f=lambda v: '-' if v is None else str(round(v,4)) if isinstance(v,float) else str(v)
 body.append('<tr><td>'+html.escape(r['sample_id'])+'</td><td>'+html.escape(r['status'])+'</td><td>'+str(r.get('original_expression','-'))+'</td><td>'+str(r.get('anonymized_expression','-'))+'</td><td>'+str(r.get('expression_consistent','-'))+'</td><td>'+f(r.get('anonymized_sface_cosine'))+'</td><td><a href="../'+r['result_dir'].replace(chr(92),'/').removeprefix('outputs/')+'/comparison.png">逐图对比</a></td></tr>')
thumb.save(out/'CONTACT_SHEET.png')
page="""<!doctype html><meta charset="utf-8"><title>FALCO 首批30张实验</title><style>body{font:16px system-ui;max-width:1250px;margin:32px auto;line-height:1.7}table{border-collapse:collapse;width:100%}td,th{border:1px solid #ddd;padding:6px}img{max-width:100%}.note{background:#fff4d9;padding:16px}</style><h1>FALCO 首批30张：基线实验</h1>"""
page+=f'<p>计划 {summary["planned"]} 张；完成评价 {summary["evaluated"]} 张。表情预测一致率：{summary["expression_consistency"]:.2%}。独立 SFace 有效配对：{summary["sface_valid_pairs"]}。</p>'
page+='<div class="note">身份分类准确率尚未完成：Pins 公开下载接口返回404，当前 CelebA-HQ 镜像不含身份标签。SFace余弦相似度不能代替准确率。当前未做针对性优化，也不能与队友不同数据、不同识别模型的分数直接排名。</div>'
page+=f'<p>表情模型在分层 FER 测试样本 {summary["fer_test_sample_n"]} 张上的准确率：{summary["fer_test_sample_accuracy"]:.2%}，不是全量成绩。样本按数据顺序选取，不是随机代表性抽样。</p>'
page+='<p>每格左原图、右匿名图。点击表内链接查看更大对比。</p><img src="CONTACT_SHEET.png"><table><tr><th>样本</th><th>状态</th><th>原图表情</th><th>匿名图表情</th><th>一致</th><th>独立身份余弦</th><th>图片</th></tr>'+''.join(body)+'</table>'
page+='<p>参数：16候选、50步、margin=0、seed=2026；小样本、直接输入已有对齐人脸、混合精度，与论文完整协议不同。失败样本及检测状态见 per_image.csv。表情无人工标签，一致不等于正确；身份无真实标签，不计算身份分类准确率。模型、配置及数据来源见 MODEL_AND_DATA_SOURCES.json。</p>'
(out/'REPORT.html').write_text(page,encoding='utf-8')
print('Report saved',out/'REPORT.html')
