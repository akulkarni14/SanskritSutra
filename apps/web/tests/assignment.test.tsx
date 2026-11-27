import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter } from 'react-router-dom';
import { beforeEach, expect, test, vi } from 'vitest';
import App from '../src/app/App';

const summary = {status:'trained', results:{base_dense:{'recall@5':.2,'recall@10':.3,'mrr@10':.1,'ndcg@10':.2},trained_dense:{'recall@5':.3,'recall@10':.4,'mrr@10':.2,'ndcg@10':.3}}, generation:{enabled:true,provider:'ollama',model:'mistral:latest'}, dataset:{version:'fixture',files:{train:{count:100,sha256:'train-hash'},dev:{count:20,sha256:'dev-hash'},test:{count:30,sha256:'test-hash'}},audit:{train:{original:200,excluded:2},dev:{original:40,excluded:1},test:{original:60,excluded:1}}}, parameters:{epochs:20,batch_size:32,seed:42,device:'cpu'},history:[],failures:[],limitations:['Fixture limitation']};
const evidence = {query:'king brothers', warning:'Unverified candidates', results:[{id:'p1',sanskrit:'योग',english:'Fixture translation',source_url:'https://example.org/source',score:.7,source_split:'test',source_line:1,licence:'Apache-2.0'}]};
const fetchMock = vi.fn();
beforeEach(() => {localStorage.clear(); document.documentElement.dataset.theme=''; vi.stubGlobal('fetch',fetchMock); fetchMock.mockReset(); fetchMock.mockImplementation(async (url:string) => ({ok:true,json:async()=>url.endsWith('/summary') ? summary : evidence}));});
function mount(path='/') {render(<MemoryRouter initialEntries={[path]}><App/></MemoryRouter>);}

test('assignment homepage navigation', async()=>{
  mount(); expect(await screen.findByRole('heading',{name:/Across languages/})).toBeInTheDocument();
  expect(screen.getByText('100')).toBeInTheDocument();
  expect(screen.getByRole('link',{name:'Experiments'})).toHaveAttribute('href','/experiments');
  expect(screen.getByRole('link',{name:'Dataset'})).toHaveAttribute('href','/dataset');
});
test('theme preference switches and is saved locally', async()=>{
  mount(); const user=userEvent.setup();
  await screen.findByRole('heading',{name:/Across languages/});
  await user.click(screen.getByRole('button',{name:'Switch to dark mode'}));
  expect(document.documentElement.dataset.theme).toBe('dark');
  expect(localStorage.getItem('crosslingual-theme')).toBe('dark');
  expect(screen.getByRole('button',{name:'Switch to light mode'})).toBeInTheDocument();
});
test('search renders attributed source evidence and explanation', async()=>{
  mount(); const user=userEvent.setup();
  await user.type(await screen.findByLabelText('Retrieval query'),'king brothers');
  await user.click(screen.getByRole('button',{name:'Retrieve passages'}));
  expect(await screen.findByText('Fixture translation')).toBeInTheDocument();
  expect(screen.getByText(/M. N. Dutt/)).toBeInTheDocument();
  expect(screen.getByRole('link',{name:/Inspect original record/})).toHaveAttribute('href','https://example.org/source');
  fetchMock.mockResolvedValue({ok:true,json:async()=>({status:'generated',interpretation:'Tentative answer',citations:['p1'],warning:'AI interpretation, not verified.',evidence})});
  await user.click(screen.getByRole('button',{name:'Explain retrieved evidence'}));
  expect(await screen.findByText('Tentative answer')).toBeInTheDocument();
  expect(screen.getByText('AI interpretation, not verified.')).toBeInTheDocument();
  const call=fetchMock.mock.calls.find(c=>c[0].endsWith('/search'));
  expect(JSON.parse(call![1].body)).toEqual({query:'king brothers',limit:5,input_script:'auto',passage_mode:'chunked'});
});
test('search API errors stay visible', async()=>{
  mount(); const user=userEvent.setup(); await user.type(await screen.findByLabelText('Retrieval query'),'king');
  fetchMock.mockResolvedValue({ok:false,status:503,json:async()=>({detail:'Checkpoint unavailable'})});
  await user.click(screen.getByRole('button',{name:'Retrieve passages'}));
  expect(await screen.findByRole('alert')).toHaveTextContent('Checkpoint unavailable');
});

test('explicit IAST and original mode are sent to retrieval',async()=>{
  mount();const user=userEvent.setup();
  await user.type(await screen.findByLabelText('Retrieval query'),'rāmaḥ');
  await user.selectOptions(screen.getByLabelText('Input format'),'iast');
  await user.selectOptions(screen.getByLabelText('Passage handling'),'original');
  await user.click(screen.getByRole('button',{name:'Retrieve passages'}));
  await screen.findByText('Fixture translation');
  const call=fetchMock.mock.calls.find(c=>c[0].endsWith('/search'));
  expect(JSON.parse(call![1].body)).toMatchObject({query:'rāmaḥ',input_script:'iast',passage_mode:'original'});
});
test('experiments renders actual response metrics', async()=>{
  mount('/experiments'); expect(await screen.findByRole('heading',{name:'Measure the change.'})).toBeInTheDocument();
  expect(screen.getByText('0.4000')).toBeInTheDocument();
  expect(screen.getByRole('button',{name:'Export experiment'})).toBeInTheDocument();
});
test('dataset exposes provenance and checksums', async()=>{
  mount('/dataset'); await screen.findByRole('heading',{name:'Know what the model sees.'});
  await userEvent.setup().click(screen.getByText('Inspect split checksums'));
  expect(screen.getByText('train-hash')).toBeVisible();
});
test('missing checkpoint disables retrieval with an honest state', async()=>{
  fetchMock.mockResolvedValue({ok:true,json:async()=>({status:'not_trained'})}); mount();
  expect(await screen.findByText(/No trained checkpoint is available/)).toBeInTheDocument();
  expect(screen.getByRole('button',{name:'Retrieve passages'})).toBeDisabled();
});
test('summary error can be retried', async()=>{
  fetchMock.mockRejectedValueOnce(new Error('Offline')); mount(); expect(await screen.findByRole('alert')).toHaveTextContent('Offline');
  await userEvent.setup().click(screen.getByRole('button',{name:'Retry connection'}));
  await waitFor(()=>expect(screen.getByText('Checkpoint available')).toBeInTheDocument());
});
