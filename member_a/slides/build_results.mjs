export async function populateResults({presentation,input}) {
  if(presentation.slides.items.length>1) presentation.slides.delete(Array.from({length:presentation.slides.items.length-1},(_,i)=>i+1));
  function text(s,v,x,y,w,h,size=20,bold=false,color='#334155') {
    const t=s.shapes.add({geometry:'textbox',position:{left:x,top:y,width:w,height:h}});
    t.text=v;t.text.style={fontFamily:'Arial',fontSize:size+'pt',bold,color};
  }
  const results=presentation.slides.add({width:1280,height:720});results.background.fill='#F8FAFC';
  text(results,'Validation and July final test',70,45,1140,85,40,true,'#152B4A');
  text(results,'B inputs only; model and baseline scored on identical rows',74,140,1130,50,22,false,'#475569');
  for(const [fold,left,label] of [['all',55,'March–June validation'],['test',655,'July final test']]) {
    const d=input.results.filter(x=>x.fold===fold);
    const rf=[5,15,30].map(h=>d.find(x=>x.horizon===h && x.model==='rf'));
    const base=[5,15,30].map(h=>d.find(x=>x.horizon===h && x.model==='baseline'));
    text(results,label,left+15,207,550,45,23,true,'#152B4A');
    const max=Math.ceil(Math.max(...base.map(x=>x.rmse),...rf.map(x=>x.rmse))*12)/10;
    results.charts.add('bar',{
      position:{left,top:260,width:570,height:335},titlePlacement:'none',
      categories:['H = 5','H = 15','H = 30'],
      series:[{name:'Baseline',values:base.map(x=>x.rmse),fill:'#A1AAB6'},
              {name:'Random Forest',values:rf.map(x=>x.rmse),fill:'#255F85'}],
      hasLegend:true,legend:{position:'bottom',overlay:false,textStyle:{typeface:'Arial',fontSize:19}},
      barOptions:{direction:'column',grouping:'clustered',gapWidth:75},
      xAxis:{textStyle:{typeface:'Arial',fontSize:20,fill:'#334155'}},
      yAxis:{min:0,max,numberFormatCode:'0.0',title:{text:'RMSE of log RV',textStyle:{typeface:'Arial',fontSize:18}},
        textStyle:{typeface:'Arial',fontSize:18,fill:'#475569'},majorGridlines:{fill:'#E2E8F0',width:1}},
      dataLabels:{showValue:true,position:'outEnd',numberFormatCode:'0.000',textStyle:{typeface:'Arial',fontSize:18,bold:true,fill:'#152B4A'}},
      chartFill:'#F8FAFC',plotAreaFill:'#F8FAFC'
    });
  }
  text(results,'Shared zero future/past RV exclusions apply. July did not select parameters.',74,645,1130,40,17,false,'#64748B');
  results.speakerNotes.text='Source: results/self_check.csv, fold=all for four-fold pooled validation and fold=test for the July holdout. Scores are recomputed on identical model/baseline row keys. Baseline is log_rv_H. The shared exclusion of zero future RV depends on the outcome; metrics describe retained rows. '+JSON.stringify(input.results);
  const finding=presentation.slides.add({width:1280,height:720});finding.background.fill='#F8FAFC';
  text(finding,'Final model feature importance',70,45,1140,85,40,true,'#152B4A');
  text(finding,'H = 15 forest fitted on January–June; eight largest inputs',74,140,1130,50,22,false,'#475569');
  const top=input.final_importance.filter(x=>x.horizon===15).sort((a,b)=>b.importance-a.importance).slice(0,8);
  finding.charts.add('bar',{
    position:{left:40,top:215,width:850,height:395},titlePlacement:'none',categories:top.map(x=>x.feature),
    series:[{name:'Importance',values:top.map(x=>x.importance),fill:'#255F85'}],
    hasLegend:false,barOptions:{direction:'bar',grouping:'clustered',gapWidth:55},
    xAxis:{visible:true,textStyle:{typeface:'Arial',fontSize:18,fill:'#334155'},majorGridlines:null},
    yAxis:{min:0,max:Math.ceil(top[0].importance*12)/10,numberFormatCode:'0%',textStyle:{typeface:'Arial',fontSize:19,fill:'#475569'}},
    dataLabels:{showValue:true,position:'outEnd',numberFormatCode:'0.0%',textStyle:{typeface:'Arial',fontSize:20,bold:true,fill:'#152B4A'}},
    chartFill:'#F8FAFC',plotAreaFill:'#F8FAFC'
  });
  text(finding,'Largest split share',920,235,300,50,22,true,'#152B4A');
  text(finding,top[0].feature,920,300,300,65,24,true,'#255F85');
  text(finding,(top[0].importance*100).toFixed(1)+'%',920,365,300,65,36,true,'#255F85');
  text(finding,'19 B inputs\nNo C inputs\n300 full-bootstrap trees',920,465,300,125,19);
  text(finding,'Impurity importance is descriptive. Correlated inputs share credit; causal effects are not measured.',74,645,1130,45,17,false,'#64748B');
  finding.speakerNotes.text='Source: results/final_model_feature_importance.csv; the saved H=15 final model is trained only on January-June. Impurity shares do not measure incremental ablation gains. Compared with the earlier 45-input run, both feature set and fitting/search budgets changed, so score differences are not a controlled test of C features. Main run wall minutes: '+input.runtime_minutes;
  return {slides:presentation.slides.items.length};
}
