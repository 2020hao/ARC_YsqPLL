"""Keep every sample and its order while avoiding a terminal singleton batch."""


def minimum_two_batches(indices,batch_size):
    if batch_size<3:raise ValueError('Batch size at least 3 required')
    previous=None;current=[]
    for index in indices:
        current.append(index)
        if len(current)==batch_size:
            if previous is not None:yield previous
            previous=current;current=[]
    if len(current)==1:
        if previous is None:raise ValueError('Cannot train BatchNorm on one sample')
        yield previous[:-1]
        yield previous[-1:]+current
    else:
        if previous is not None:yield previous
        if current:yield current


class MinimumTwoBatchSampler:
    def __init__(self,sampler,batch_size):
        self.sampler=sampler;self.batch_size=batch_size
        if len(sampler)<2 or batch_size<3:raise ValueError('Invalid minimum batch')

    def __iter__(self):return minimum_two_batches(iter(self.sampler),self.batch_size)

    def __len__(self):return (len(self.sampler)+self.batch_size-1)//self.batch_size
