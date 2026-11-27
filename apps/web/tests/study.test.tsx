import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { beforeEach, expect, test, vi } from 'vitest';
import Study from '../src/app/Study';

const fetchMock=vi.fn();
beforeEach(()=>{vi.stubGlobal('fetch',fetchMock);fetchMock.mockReset();});
test('missing study has an honest empty state',async()=>{
  fetchMock.mockResolvedValue({ok:true,json:async()=>({status:'not_run',message:'Run the study first'})});
  render(<Study/>);expect(await screen.findByText('Run the study first')).toBeInTheDocument();
});
test('study API failures can be retried',async()=>{
  fetchMock.mockRejectedValueOnce(new Error('Study unavailable'));
  render(<Study/>);expect(await screen.findByRole('alert')).toHaveTextContent('Study unavailable');
  fetchMock.mockResolvedValue({ok:true,json:async()=>({status:'not_run',message:'Not run yet'})});
  await userEvent.setup().click(screen.getByRole('button',{name:'Retry study'}));
  expect(await screen.findByText('Not run yet')).toBeInTheDocument();
});
test('renders response statistics and study boundaries',async()=>{
  const metrics=Object.fromEntries(['recall@5','recall@10','mrr@10','ndcg@10'].map(k=>[k,{mean:.123,sample_std:.005}]));
  fetchMock.mockResolvedValue({ok:true,json:async()=>({status:'completed',selected:'fixture-seed42',seeds:[42,43,44],
    aggregate:{large_inbatch:metrics},candidate_count:100,evaluated_queries:10,checkpoint_available:false,
    limitations:['Fixture limitation'],runs:[]})});
  render(<Study/>);expect(await screen.findByText('4,096 pairs · in-batch')).toBeInTheDocument();
  expect(screen.getAllByText('0.1230 ± 0.0050')).toHaveLength(4);
  expect(screen.getByRole('heading',{name:'Study boundaries'})).toBeInTheDocument();
  expect(screen.getByRole('button',{name:'Search study checkpoint'})).toBeDisabled();
});
