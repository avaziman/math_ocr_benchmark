from UniMERNet.cdm.app import calculate_metric_single

def calculate_cdm_accuracy(groundtruth: str, prediction: str) -> float: 
    """  
    Evaluate CDM accuracy between groundtruth and prediction LaTeX strings.  
      
    Args:  
        groundtruth (str): Ground truth LaTeX string  
        prediction (str): Predicted LaTeX string  
          
    Returns accuracy
    """  
    return calculate_metric_single(groundtruth, prediction)[0]