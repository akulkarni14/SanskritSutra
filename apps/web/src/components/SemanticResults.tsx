import { useEffect, useState } from 'react';
import { api, download, type Metrics } from '../lib/api';

type Evaluation = {metrics: Metrics; queries: {id:string; query:string; missed:string[]; metrics:Metrics}[]; excluded:string[]};
type SemanticReport = {status:string; message?:string; authorship:string; candidate_count:number;
  split_counts:Record<string,number>; selection:{selected:string; criterion:string};
  test:Record<string,Evaluation>; dev:Record<string,Evaluation>; limitations:string[]};
const names:Record<string,string> = {sanskrit_dense:'Direct Sanskrit windows',translation_dense:'Translation dense',
  translation_lexical:'Translation BM25',translation_hybrid:'Translation hybrid',bilingual_hybrid:'Bilingual hybrid',translation_weighted:'Translation-weighted hybrid'};
const keys=['recall@5','recall@10','mrr@10','ndcg@10'];

export default function SemanticResults(){
  const [data,setData]=useState<SemanticReport>();const [error,setError]=useState('');
  function load(){setError('');api<SemanticReport>('semantic').then(setData).catch(e=>setError(e.message));}
  useEffect(load,[]);
  if(error)return <section className="panel" role="alert">{error} <button className="button secondary" onClick={load}>Retry semantic results</button></section>;
  if(!data)return <p role="status">Loading conceptual-search results…</p>;
  if(data.status!=='completed')return <section className="panel"><h2>Conceptual-search evaluation</h2><p>{data.message}</p></section>;
  const selected=data.test[data.selection.selected];
  return <section className="panel" aria-labelledby="semantic-heading"><span className="eyebrow">SEPARATE DIAGNOSTIC · NO NEW WEIGHT TRAINING</span>
    <div className="section-top"><h2 id="semantic-heading">Beyond translation lookup.</h2><button className="button secondary" onClick={()=>download(data,'semantic-search-experiment.json')}>Export semantic results</button></div>
    <p>{data.split_counts.dev} development questions · {data.split_counts.test} test questions · {data.split_counts.unsupported} unsupported diagnostics · {data.candidate_count.toLocaleString()} candidates.</p>
    <p className="notice">AI-authored questions and provisional AI-reviewed judgments—not independent human validation. Incomplete pooled labels can bias these scores. Do not compare them directly with the translation-query benchmark below.</p>
    <p>Selected on development MRR@10: <strong>{names[data.selection.selected] || data.selection.selected}</strong>. Translation-assisted retrieval searches attributed English metadata and returns linked Sanskrit; it does not establish stronger Sanskrit-only embeddings.</p>
    <div className="table-scroll"><table><caption>Conceptual test questions · scores from the saved experiment</caption><thead><tr><th>Method</th>{keys.map(k=><th key={k}>{k}</th>)}</tr></thead><tbody>{Object.entries(data.test).map(([name,result])=><tr key={name} className={name===data.selection.selected?'highlight':''}><th scope="row">{names[name] || name}{name===data.selection.selected && <span className="table-tag">DEV SELECTED</span>}</th>{keys.map(k=><td key={k}>{result.metrics[k].toFixed(4)}</td>)}</tr>)}</tbody></table></div>
    <details><summary>Inspect development selection</summary><ul>{Object.entries(data.dev).map(([name,result])=><li key={name}>{names[name] || name}: MRR@10 {result.metrics['mrr@10'].toFixed(4)}</li>)}</ul></details>
    <details><summary>Questions and remaining retrieval errors</summary>{selected.queries.map(q=><article key={q.id}><h3>{q.id} · {q.query}</h3><p>{q.missed.length ? `Judged relevant passages missed in top 10: ${q.missed.join(', ')}` : 'All judged positives retrieved in top 10; unjudged relevance remains unknown.'}</p></article>)}</details>
    <details><summary>Annotation and evaluation limitations</summary><p>{data.authorship}</p><ul>{data.limitations.map(s=><li key={s}>{s}</li>)}</ul><p>Unsupported questions are excluded from relevance metrics; returning ranked passages is not evidence of answerability.</p></details>
  </section>;
}
