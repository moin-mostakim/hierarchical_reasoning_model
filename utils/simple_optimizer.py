"""
Simple manual optimizer implementation to work around PyTorch circular import issues.
"""

import torch


class SimpleAdam:
    """
    Simple Adam optimizer implementation.
    Workaround for PyTorch circular import issues.
    """
    
    def __init__(self, params, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0):
        self.params = list(params)
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.weight_decay = weight_decay
        
        # Initialize state
        self.state = {}
        for param in self.params:
            self.state[param] = {
                'step': 0,
                'exp_avg': torch.zeros_like(param.data),
                'exp_avg_sq': torch.zeros_like(param.data)
            }
    
    def zero_grad(self):
        """Zero gradients for all parameters."""
        for param in self.params:
            if param.grad is not None:
                param.grad.zero_()
    
    def step(self):
        """Perform a single optimization step."""
        for param in self.params:
            if param.grad is None:
                continue
            
            grad = param.grad.data
            
            # Apply weight decay
            if self.weight_decay != 0:
                grad = grad.add(param.data, alpha=self.weight_decay)
            
            state = self.state[param]
            state['step'] += 1
            
            # Update biased first moment estimate
            state['exp_avg'].mul_(self.beta1).add_(grad, alpha=1 - self.beta1)
            
            # Update biased second raw moment estimate
            state['exp_avg_sq'].mul_(self.beta2).addcmul_(grad, grad, value=1 - self.beta2)
            
            # Compute bias-corrected first moment estimate
            bias_correction1 = 1 - self.beta1 ** state['step']
            bias_correction2 = 1 - self.beta2 ** state['step']
            
            step_size = self.lr / bias_correction1
            
            # Update parameters
            denom = (state['exp_avg_sq'].sqrt() / (bias_correction2 ** 0.5)).add_(self.eps)
            param.data.addcdiv_(state['exp_avg'], denom, value=-step_size)


class SimpleSGD:
    """
    Simple SGD optimizer implementation.
    """
    
    def __init__(self, params, lr=1e-2, momentum=0, weight_decay=0):
        self.params = list(params)
        self.lr = lr
        self.momentum = momentum
        self.weight_decay = weight_decay
        
        # Initialize state
        self.state = {}
        for param in self.params:
            if self.momentum != 0:
                self.state[param] = {
                    'momentum_buffer': torch.zeros_like(param.data)
                }
    
    def zero_grad(self):
        """Zero gradients for all parameters."""
        for param in self.params:
            if param.grad is not None:
                param.grad.zero_()
    
    def step(self):
        """Perform a single optimization step."""
        for param in self.params:
            if param.grad is None:
                continue
            
            grad = param.grad.data
            
            # Apply weight decay
            if self.weight_decay != 0:
                grad = grad.add(param.data, alpha=self.weight_decay)
            
            # Apply momentum
            if self.momentum != 0:
                state = self.state[param]
                if 'momentum_buffer' in state:
                    state['momentum_buffer'].mul_(self.momentum).add_(grad)
                    grad = state['momentum_buffer']
                else:
                    state['momentum_buffer'] = grad.clone()
            
            # Update parameters
            param.data.add_(grad, alpha=-self.lr)

