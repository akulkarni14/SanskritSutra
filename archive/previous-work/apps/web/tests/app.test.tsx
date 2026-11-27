import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter } from 'react-router-dom';
import { beforeEach, expect, test, vi } from 'vitest';
import App from '../src/app/App';
import { PassageCard } from '../src/components/ui';
import type { Passage } from '../src/lib/api';

const passage: Passage = {passage_id:'dcs-50186', text_id:'dcs-52', text_title:'Yogasūtra', verse_ref:'YS, 1.2.1', sanskrit_text:'yogaś cittavṛttinirodhaḥ', transliteration:'yogaś cittavṛttinirodhaḥ', devanagari:'योगश्चित्तवृत्तिनिरोधः', script:'IAST', source_id:'dcs', edition_id:null, page_ref:null, licence_id:'CC-BY-4.0', processing_version:'1.0', lemmas:['citta'], translations:[], provenance:{source_url:'https://example.org/source', source_record_id:'50186', retrieved_at:'2026-11-04', source_sha256:'a'.repeat(64), processing:['source fixture']}};
const fetchMock = vi.fn();
beforeEach(() => {
  vi.stubGlobal('fetch', fetchMock); fetchMock.mockReset();
  fetchMock.mockImplementation(async (url: string) => {
    const body = url.endsWith('/health') ? {passages:186, generation_enabled:false} : url.endsWith('/corpus/texts') ? [{text_id:'dcs-52', title:'Yogasūtra', passages:186}] : url.endsWith('/daily-passage') ? passage : url.endsWith('/progress') ? {read:[], challenges:[]} : [];
    return {ok:true, json:async () => body};
  });
});

test('search submits selected method and renders low-evidence state', async () => {
  const user = userEvent.setup();
  render(<MemoryRouter><App/></MemoryRouter>);
  await user.type(screen.getByLabelText('Research query'), 'unsupported query');
  await user.click(screen.getByLabelText('Dense · semantic'));
  fetchMock.mockImplementation(async (url: string) => ({ok:true, json:async () => url.endsWith('/search') ? {query:'unsupported query', method:'dense', results:[], warning:'Insufficient evidence in this corpus.', corpus_version:'test'} : []}));
  await user.click(screen.getByRole('button', {name:'Explore texts'}));
  expect(await screen.findByText('No source matches')).toBeInTheDocument();
  expect(screen.getByText('Insufficient evidence in this corpus.')).toBeInTheDocument();
  const call = fetchMock.mock.calls.find(c => c[0].endsWith('/search'));
  expect(JSON.parse(call![1].body)).toMatchObject({query:'unsupported query', method:'dense'});
});

test('source reference and translation attribution remain visible', () => {
  render(<MemoryRouter><PassageCard passage={{...passage, translations:[{translation_id:'fixture', text:'Test translation fixture', translator:'Fixture translator', licence_id:'CC0-1.0', source_url:'https://example.org'}]}}/></MemoryRouter>);
  expect(screen.getByText('YS, 1.2.1')).toBeInTheDocument();
  expect(screen.getByText(/Fixture translator/)).toBeInTheDocument();
  expect(screen.getByRole('link', {name:/Inspect source/})).toHaveAttribute('href','/passages/dcs-50186');
});

test('API failure is displayed without fake results', async () => {
  render(<MemoryRouter><App/></MemoryRouter>);
  const user = userEvent.setup(); await user.type(screen.getByLabelText('Research query'),'citta');
  fetchMock.mockResolvedValue({ok:false, status:503, json:async () => ({detail:'Dense index is unavailable'})});
  await user.click(screen.getByRole('button', {name:'Explore texts'}));
  expect(await screen.findByRole('alert')).toHaveTextContent('Dense index is unavailable');
});

test('document upload rejects oversized PDF', async () => {
  render(<MemoryRouter initialEntries={['/documents']}><App/></MemoryRouter>);
  const file = new File(['test'],'large.pdf',{type:'application/pdf'});
  Object.defineProperty(file,'size',{value:9*1024*1024});
  await userEvent.setup().upload(screen.getByLabelText('Choose PDF'),file);
  expect(await screen.findByRole('alert')).toHaveTextContent('no larger than 8 MiB');
});

test('challenge uses deterministic backend feedback and local progress', async () => {
  fetchMock.mockImplementation(async (url: string) => ({ok:true, json:async () => url.endsWith('/challenges') ? [{challenge_id:'source-ys-1-2', prompt:'Which reference?', options:[{id:'ys-1-2',label:'YS, 1.2.1'}], sanskrit_text:passage.sanskrit_text}] : url.endsWith('/attempt') ? {correct:true, explanation:'Checked source metadata.', passage_id:passage.passage_id} : url.endsWith('/daily-passage') ? passage : {read:[], challenges:[]}}));
  render(<MemoryRouter initialEntries={['/learn']}><App/></MemoryRouter>);
  const user = userEvent.setup();
  await user.click(await screen.findByLabelText('YS, 1.2.1'));
  await user.click(screen.getByRole('button',{name:'Check reference'}));
  expect(await screen.findByText('That reference matches.')).toBeInTheDocument();
  expect(screen.getByText('Checked source metadata.')).toBeInTheDocument();
  await user.click(screen.getByRole('button',{name:'Reset local progress'}));
  await waitFor(() => expect(fetchMock.mock.calls.some(c => c[1]?.method === 'DELETE')).toBe(true));
});

test('navigation exposes accessible mobile toggle', async () => {
  render(<MemoryRouter><App/></MemoryRouter>);
  const toggle = screen.getByRole('button',{name:'Toggle navigation'});
  expect(toggle).toHaveAttribute('aria-expanded','false');
  await userEvent.setup().click(toggle);
  expect(toggle).toHaveAttribute('aria-expanded','true');
});
