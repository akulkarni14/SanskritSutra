import { Link } from 'react-router-dom';
import { ArrowUpRight, BookOpen, Info } from 'lucide-react';
import type { Passage, Method } from '../lib/api';

export function Notice({children, error = false}: {children: React.ReactNode; error?: boolean}) {
  return <div className={`notice ${error ? 'error' : ''}`} role={error ? 'alert' : 'status'}><Info size={17}/><div>{children}</div></div>;
}
export function Loading() { return <div className="loading" role="status"><span/> Reading the local archive…</div>; }
export function MethodSelect({value, onChange}: {value: Method; onChange: (value: Method) => void}) {
  return <fieldset className="method-selector"><legend>Retrieval method</legend>{(['bm25','dense','hybrid'] as Method[]).map(method => <label key={method} className={value === method ? 'selected' : ''}><input type="radio" name="method" value={method} checked={value === method} onChange={() => onChange(method)}/>{method === 'bm25' ? 'BM25 · lexical' : method === 'dense' ? 'Dense · semantic' : 'Hybrid · RRF'}</label>)}</fieldset>;
}
export function PassageCard({passage: p, selected, onSelect}: {passage: Passage; selected?: boolean; onSelect?: () => void}) {
  return <article className="passage-card"><div className="card-top"><span className="eyebrow"><BookOpen size={14}/>{p.text_title}</span><span className="reference">{p.verse_ref}</span></div>
    <span className="script-label">{p.devanagari ? 'Devanagari · generated display' : `Original source · ${p.script}`}</span>
    <p className="sanskrit" lang="sa">{p.devanagari || p.sanskrit_text}</p>
    {p.devanagari && <><span className="script-label">Original source · IAST</span><p className="transliteration" lang="sa-Latn">{p.sanskrit_text}</p></>}
    {p.translations.length ? p.translations.map(t => <blockquote key={t.translation_id}>{t.text}<cite>Translation: {t.translator} · {t.licence_id}</cite></blockquote>) : <p className="muted small">No attributed translation in this source collection.</p>}
    <div className="card-bottom"><Link to={`/passages/${p.passage_id}`} className="text-link">Inspect source <ArrowUpRight size={15}/></Link>{onSelect && <button className={`small-button ${selected ? 'active' : ''}`} onClick={onSelect}>{selected ? 'Remove from comparison' : 'Compare passage'}</button>}<span className="licence">{p.licence_id}</span></div>
  </article>;
}
