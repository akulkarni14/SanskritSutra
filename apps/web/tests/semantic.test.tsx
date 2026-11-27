import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { beforeEach, expect, test, vi } from 'vitest';
import SemanticResults from '../src/components/SemanticResults';
const fetchMock=vi.fn();
beforeEach(()=>{vi.stubGlobal('fetch',fetchMock);fetchMock.mockReset();});
test('semantic results preserve empty state',async()=>{
  fetchMock.mockResolvedValue({ok:true,json:async()=>({status:'not_run',message:'No saved semantic experiment'})});
  render(<SemanticResults/>);expect(await screen.findByText('No saved semantic experiment')).toBeInTheDocument();
});
test('semantic errors support retry',async()=>{
  fetchMock.mockRejectedValueOnce(new Error('Report unavailable'));
  render(<SemanticResults/>);expect(await screen.findByRole('alert')).toHaveTextContent('Report unavailable');
  fetchMock.mockResolvedValue({ok:true,json:async()=>({status:'not_run',message:'Not yet run'})});
  await userEvent.setup().click(screen.getByRole('button',{name:'Retry semantic results'}));
  expect(await screen.findByText('Not yet run')).toBeInTheDocument();
});
test('semantic table uses API metrics and discloses provisional labels',async()=>{
  const result={metrics:{'recall@5':.12,'recall@10':.34,'mrr@10':.56,'ndcg@10':.78},queries:[],excluded:[]};
  fetchMock.mockResolvedValue({ok:true,json:async()=>({status:'completed',candidate_count:9,
    split_counts:{dev:6,test:12,unsupported:2},selection:{selected:'translation_dense'},
    test:{translation_dense:result},dev:{translation_dense:result},limitations:['Incomplete pool'],authorship:'AI-authored fixture'})});
  render(<SemanticResults/>);expect(await screen.findByText('0.3400')).toBeInTheDocument();
  expect(screen.getByText(/not independent human validation/)).toBeInTheDocument();
  expect(screen.getByRole('button',{name:'Export semantic results'})).toBeEnabled();
});
