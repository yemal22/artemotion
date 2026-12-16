import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import expit, logit, logsumexp

from st2 import Translation, infer_source_counts, prior, visual_offset


class GradedTranslation(Translation):
    """Fit a shared painting score with both a bias and a sensitivity per language."""
    def __init__(self, k, n, ids, slope_penalty=35.0):
        self.mu = prior(k, n, ids)
        weight = np.where(n[ids] >= 5, 1.0, 0.40)
        nn, kk = n[ids] * weight, k[ids] * weight
        bias = logit(self.mu.clip(.03, .97))
        slope = np.ones_like(bias)
        locations = np.zeros(len(ids))
        for _ in range(25):
            p = expit(locations[:, None] * slope + bias)
            gradient = ((kk - nn * p) * slope).sum(1) - 0.65 * locations
            hessian = (nn * p * (1-p) * slope**2).sum(1) + 0.65
            locations += (gradient / hessian).clip(-1.0, 1.0)
            p = expit(locations[:, None] * slope + bias)
            bias += (((kk - nn * p).sum(0) - 3 * bias) / ((nn * p * (1-p)).sum(0) + 3)).clip(-.7, .7)
            p = expit(locations[:, None] * slope + bias)
            slope += (((kk - nn * p) * locations[:, None]).sum(0) - slope_penalty*(slope-1)) / (
                (nn * p * (1-p) * locations[:, None]**2).sum(0) + slope_penalty
            )
            slope = slope.clip(.35, 2.25)
        self.bias, self.slope, self.locations = bias, slope, locations
        self.width = max(float(np.std(locations)) * 1.12, .30)
        self.nodes, quadrature = np.polynomial.hermite.hermgauss(24)
        self.log_weight = np.log(quadrature) - 0.5 * np.log(np.pi)

    def posterior(self, query, visual=None, width_multiplier=1.0, reliability=1., residual=None):
        k, n = infer_source_counts(query.source)
        offsets = self.nodes * np.sqrt(2) * self.width * width_multiplier
        anchor = 0. if visual is None else visual[query.painting, None]
        offsets = np.broadcast_to(anchor + offsets, (len(query.painting), len(offsets)))
        logits = self.bias[None, None, :] + self.slope[None, None, :] * offsets[:, :, None]
        if residual is not None:
            logits += residual[query.painting, None, :]
        log_likelihood = np.einsum("cl,chl->ch", k, logits)
        log_likelihood -= np.einsum("cl,chl->ch", n, np.logaddexp(0, logits))
        mass = reliability * log_likelihood + self.log_weight
        mass = np.exp(mass - logsumexp(mass, axis=1, keepdims=True))
        return np.einsum("ch,chl->cl", mass, expit(logits))[query.context, query.language]


def image_residual(kernel, k, n, ids, model, penalty):
    """Learn small language-specific corrections from the frozen image kernel."""
    p = expit(model.bias + model.locations[:, None] * model.slope)
    residual = np.zeros_like(k)
    for language in range(n.shape[1]):
        eligible = n[ids, language] >= 5
        if eligible.sum() < 30:
            continue
        examples = ids[eligible]
        expected = p[eligible, language]
        mass = n[examples, language]
        precision = (mass * expected * (1-expected)).clip(.10)
        target = (k[examples, language] - mass*expected) / precision
        gram = kernel[np.ix_(examples, examples)].copy()
        gram.flat[::len(examples)+1] += penalty/precision
        residual[:,language] = kernel[:,examples] @ cho_solve(cho_factor(gram), target)
    return residual


def graded_model(k, n, ids, kernel, ridge=5., reliability=.8, width=.92, residual_weight=0.0):
    fit = GradedTranslation(k, n, ids)
    visual = visual_offset(kernel,ids,fit,ridge=ridge) if kernel is not None else None
    residual = residual_weight * image_residual(kernel,k,n,ids,fit,penalty=9.) if residual_weight else None
    return fit, visual, residual


def refinement(k,n,ids,query,kernel):
    base = Translation(k,n,ids)
    fit = GradedTranslation(k,n,ids)
    predictions = {"Graded no image":fit.posterior(query)}
    for alpha in (1.5,5.,15.):
        visual = visual_offset(kernel,ids,fit,ridge=alpha)
        for reliability in (.65,.85,1.):
            for width in (.85,1.):
                name = f"Graded image r={alpha:g} source={reliability:g} width={width:g}"
                predictions[name] = fit.posterior(query,visual,width_multiplier=width,reliability=reliability)
    visual = visual_offset(kernel,ids,fit,ridge=5.)
    residual = image_residual(kernel,k,n,ids,fit,penalty=9.)
    for amount in (.4,.8):
        for reliability in (.65,.85,1.):
            name = f"Graded image residual {amount:g} source={reliability:g}"
            predictions[name] = fit.posterior(query,visual,width_multiplier=.9,reliability=reliability,residual=amount*residual)
    for alpha in (1.5,5.,15.):
        visual = visual_offset(kernel,ids,base,ridge=alpha)
        predictions[f"Original Vision Bayes ridge={alpha:g}"] = base.posterior(query,visual,width_multiplier=.9)
    return predictions
