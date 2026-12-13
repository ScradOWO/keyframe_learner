// Atharva Keskar, Romit Basak, Darshan Kedari. CS 7170 Advanced Perception. 13 December 2026.
import fs from "node:fs/promises";
import path from "node:path";
import {createRequire} from "node:module";
const {Presentation, PresentationFile} = createRequire(import.meta.url)("@oai/artifact-tool");
const pres=Presentation.create({slideSize:{width:1280,height:720}});
const white="#FFFFFF",paper="#F7F9F8",ink="#102D40",teal="#006961",dim="#425B68",mint="#9BE5CF",font="Liberation Sans";

const [head,...rows]=(await fs.readFile("results/local/tables/study.csv","utf8")).trim().split(/\r?\n/).map(s=>s.split(","));
const data=rows.map(r=>Object.fromEntries(head.map((key,i)=>[key,r[i]])));
// Look up a single measured result for the frozen pilot design.
function val(m,t,k,d=2,f=1,a=.5){
 const r=data.find(r=>[r.experiment,r.method,r.rule].includes(m)&&+r.task===t&&+r.alpha===a);
 if (!r?.[k]) throw Error([m,t,k].join(" "));
 return (+r[k]*f).toFixed(d);
}
// Add editable text in slide pixels.
function txt(s,str,left,top,width,height,fontSize,color=ink,bold=false,alignment="left"){
 const b=s.shapes.add({name:str.slice(0,42),geometry:"textbox",position:{left,top,width,height},fill:"none",line:{fill:"none",width:0,style:"solid"}});
 b.text=str;b.text.style={typeface:font,fontSize,color,bold,alignment,verticalAlignment:"middle",autoFit:"none",wrap:"square",insets:{left:0,right:0,top:0,bottom:0}};
}
// Apply shared typography and speaker notes.
function slide(section,title,notes,dark=false){
 const s=pres.slides.add(),n=pres.slides.items.length;
 s.background.fill=dark?ink:paper;
 txt(s,section,64,36,1130,30,19,dark?mint:teal,true);
 if(title)txt(s,title,64,82,1152,68,46,dark?white:ink,true);
 txt(s,"CS 7170     /     Advanced Perception                                      Local pilot on a subset of M-OWODB",64,660,1030,26,17,dark?mint:dim);
 txt(s,n+"  /  8",1116,660,96,26,17,dark?mint:dim,true,"right");
 s.speakerNotes.text=notes;
 return s;
}
// Keep data editable in native PowerPoint tables.
function table(s,top,values,columnWidths,rh,hi=[],z=24){
 const t=s.tables.add({rows:values.length,columns:columnWidths.length,left:64,top,width:1152,height:values.length*rh,values,columnWidths});
 t.borders.assign({style:"solid",fill:paper,width:1});
 values.forEach((row,i)=>row.forEach((v,j)=>{
  const cell=t.getCell(i,j);
  cell.fill=!i?ink:hi.includes(i)?"#CFF0E7":i%2?white:"#EAF0F1";
  cell.text.style={typeface:font,fontSize:!i?z-2:z,color:!i?white:hi.includes(i)?teal:ink,bold:i===0||hi.includes(i),alignment:j?"center":"left",verticalAlignment:"middle"};
 }));
}
// Use the actual annotated top detection for the selected checkpoint.
async function photo(s,t,x,y,w){
 const blob=await fs.readFile("results/demo-fullwidth/task"+t+".jpg");
 s.images.add({blob,contentType:"image/jpeg",alt:"COCO image 285. Highest ranked box labelled "+(t===1?"unknown":"bear")+" after task "+t,fit:"contain",position:{left:x,top:y,width:w,height:w*640/586}});
}
let s=slide("NORTHEASTERN UNIVERSITY     /     DECEMBER 2026",null,"Allow 50 seconds. Start with the bear in the photo. A detector trained only on the first group has never been given the bear label. What should it do today, and what should change after we teach that label? Our aim is to learn without retaining every example. This is a local study on part of the ORE split. The photo is from COCO val2017, image 285, using the exploratory full-width memory.",true);
txt(s,"Open-World\nKeyframe Detection",64,144,694,167,65,white,true);
txt(s,"Can a detector learn a new class and still\nrecognize the ones it learned first?",64,350,690,104,32,mint);
txt(s,"Atharva Keskar, Romit Basak and Darshan Kedari",64,550,696,50,23,white);
await photo(s,1,776,102,432);
txt(s,"Before the detector learns the bear label",776,588,432,36,19,white,false,"center");
s=slide("01    /    RECOGNITION","The same bear across four learning tasks","Allow 80 seconds. The input image and proposal generator stay fixed across checkpoints. On the left, the top-ranked region is unknown. On the right, task two has introduced the bear class. With K of 768 and q of 4 the highest-ranked box stays bear in tasks three and four. Our reference K of 256 and q of 16 keeps calling this animal unknown. This is a selected demonstration from COCO val2017 image 285, seed zero. The image shows one prediction and the demo JSON contains all of them. Do not infer a success rate from this photograph.");
await photo(s,1,64,186,352);await photo(s,2,437,186,352);
txt(s,"Task 1    /    Unknown",64,584,352,40,23,teal,true,"center");
txt(s,"Task 2    /    Bear",437,584,352,40,23,teal,true,"center");
txt(s,"Full width (K = 768)",832,193,385,46,30,teal,true);
txt(s,"It names the bear after task 2 and keeps that label through task 4.",832,247,375,134,27);
txt(s,"Compressed reference",832,397,385,49,30,ink,true);
txt(s,"It calls this bear unknown at every stage.",832,450,378,108,27);
txt(s,"COCO val2017, image 285. Top prediction.",832,591,385,33,18,dim);
s=slide("02    /    MEMORY","A keyframe summarizes similar examples","Allow 95 seconds. The frozen SAM and DINOv2 models propose and encode the boxes, with no box refinement. The memory itself uses no backpropagation. Each local model is probabilistic PCA. A short coefficient vector can reconstruct an approximation to an example. The first patch for a class is a seed. Later candidates pay a parameter cost and must reduce the total code length. Sleep consolidates the open patches and freezes them. The frozen bytes never change, but a new class can still win an old region. The supervised logistic objectness ranker is shared by all methods.");
for (const [i,[verb,body]] of [
 ["Encode","SAM proposes boxes. Frozen DINOv2 turns each crop into 768 numbers. The reference keeps 256 PCA coordinates."],
 ["Learn","Each keyframe stores a center and up to 16 directions. After the first one, a new keyframe must reduce total coding cost."],
 ["Freeze","At the end of a task, the memory freezes the keyframes. It can discard each example’s coefficients and make the same predictions."],
 ["Decide","The cheapest encoding wins. If it costs too many bits, the detector marks the box unknown."]
].entries()){
 txt(s,verb,64,182+i*111,220,79,34,teal,true);
 txt(s,body,300,176+i*111,908,91,26,ink);
}
s=slide("03    /    EXPERIMENT","Every method sees the same boxes","Allow 80 seconds. This is a subset of the published ORE lists. Reserve the whole test and validation lists first. The local training slice uses VOC 2007 and hashed COCO samples. Only current labels reach each learning step. Earlier prototypes used some photos for calibration, so the pilot is exploratory. We preserve published duplicate test entries. The logistic ranker is shared and we mix its score equally with confidence. Our main rule accepts 95 percent of known calibration crops. The alternative ranking uses objectness alone. ORE computes AP, unknown recall, open-set errors and Wilderness Impact. The literature results in the report use different detectors and full datasets.");
const T=[1,2,3,4];
table(s,187,[["Stage","Known classes","Future classes","Training boxes"],...T.map(t=>["Task "+t,String(t*20),String(80-t*20),Number(val("ref",t,"learn_boxes",0)).toLocaleString("en-US")])],[263,290,286,313],55);
txt(s,"2,248 of 9,119 test images",64,495,550,56,35,teal,true);
txt(s,"189,811 shared proposals",661,495,555,56,35,teal,true);
txt(s,"We use the original ORE evaluator on a subset of its published test list.",64,566,1150,54,26,dim);
s=slide("04    /    RETENTION","Stable detection AP hides crop errors","Allow 90 seconds. The fixed cohort always contains the twenty task-one labels. Track this same group even as the classifier has more ways to be wrong. Its mean paired detection loss is 0.083 AP points, with a sample standard deviation of 0.030. Original-class top-one accuracy on annotated crops drops immediately in task two. Crops count each instance before rejection. Detection AP depends on which regions SAM covers and which detections rank highly. In a separate seed-zero check, old-class accuracy is 63.66 percent on VOC crops and 22.78 percent on COCO. Differences in class mix or scale may contribute. Three training seeds cannot quantify image sampling uncertainty.");
table(s,195,[["First 20 classes",...T.map(t=>"After task "+t)],["Detection mAP50",...T.map(t=>val("ref",t,"t1_map"))],["Crop accuracy",...T.map(t=>val("ref",t,"gt_acc_task1")+"%")]],[344,202,202,202,202],76,[2],27);
txt(s,"A new class can win an old example even when the old keyframe stays frozen.",64,460,1147,102,35,teal,true);
txt(s,"Reference memory, three seeds. Crops use the ground-truth boxes before rejection.",64,578,1150,44,22,dim);
s=slide("05    /    STORAGE","The reference uses about 1 MB after task 4","Allow 100 seconds. The budget charges two bytes per float, counts the projection and excludes shared components. The actual reference checkpoint and projection file take 2.058 MB. Retaining the separate deltas brings this to 3.558 MB. Adding a class took a median 6.4 milliseconds after extraction, adding 8,751 logical bytes. Compare the 1-NN and joint storage totals with the reference. Streaming LDA slightly beats the full-width memory on AP with fewer bytes. At fixed q of four, lifting K from 256 to 768 improves AP from 9.12 to 11.53. Cheaper growth at K of 256 has a much smaller effect. These settings are exploratory.");
const models=[["ref","Reference keyframes"],["fullwidth","Full width, q = 4"],["knn","1-NN"],["ncm","Class mean"],["slda","Streaming LDA"],["linear_joint","Joint linear head"],["linear_ft","Fine-tuned head"],["linear_replay_matched","Matched replay"]];
table(s,170,[["Method","Stored MB","Known mAP50","Task 1 AP loss"],...models.map(([m,label])=>[label,val(m,4,"total_bytes",3,1e-6),val(m,4,"known_map50"),val(m,4,"loss")])],[410,230,256,256],44,[1,2],23);
txt(s,"Storage counts two bytes per float. Keeping the optional deltas raises the reference to 1.777 MB.",64,577,1152,57,23,dim);
s=slide("06    /    UNKNOWN OBJECTS","More unknown labels raise recall","Allow 90 seconds. The first row keeps 95 percent of known calibration boxes. The other rows use held-out folds of seen classes to simulate unknowns and set an acceptance share. Margin compares the best and second-best scores. Null compares a class model with a pooled object model. The margin rule flags over forty boxes per image while unknown AP remains below one point. An unknown prediction can be background, a known object or a duplicate. The raw reference stays fixed. There are no unknown categories left at task four.");
const rules=[["ref","Reference"],["raw:hmean","Raw score, folds"],["margin:hmean","Margin, folds"],["null:hmean","Null model, folds"]];
table(s,187,[["Task 3 rule","U-Recall","Unknowns / image","Unknown AP50"],...rules.map(([m,label])=>[label,val(m,3,"u_recall")+"%",val(m,3,"unknown_per_image"),val(m,3,"unknown_ap50",3)])],[326,222,322,282],58,[3],25);
txt(s,"The margin rule flags about 42 boxes per image. Unknown AP stays below one point.",64,511,1140,104,34,teal,true);
s=slide("07    /    CONCLUSIONS","What the pilot establishes","Allow 75 seconds. The strongest result is compact storage with low first-group detection AP loss relative to fine-tuning and replay. A class mean is smaller, and streaming LDA is a strong competitor. We have no evidence of complete protection against forgetting or benchmark-level unknown detection. Frozen DINOv2 may have encountered the unknown classes during pretraining. The full experiment needs the remaining data including VOC 2012, plus fixed-budget unknown evaluation on calibration before any fresh test. Refer to the report for papers, sources, and the LLM assistance statement. Invite questions.",true);
txt(s,"The reference lost 0.08 AP points on task 1. Storing every example took 37 times as much space.",64,193,1142,150,44,white,true);
txt(s,"Old classes still lost decisions on individual crops. High unknown recall came with many extra detections.",64,368,1104,120,32,mint);
txt(s,"Next test",64,540,190,62,28,white,true);
txt(s,"Fix the unknown detection budget on calibration images, then evaluate the full split.",258,516,922,110,28,white);
const dir=await fs.mkdtemp(path.resolve("results/deck-"));
const target=path.join(dir,"keyframe.pptx");
await (await PresentationFile.exportPptx(pres)).save(target);
console.log(target);
