Mathias' Work:\
`BasketballDetection2`: YOLO basketball detection\
`BasketballAndKalman`: YOLO basketball detection + Kalman Filter estimate as prior for YOLO's search + Kalman modifies YOLO's detected basketball location\
`BasketballKalamnAcceleration.py`: YOLO basketball detection + Kalman Filter estimate as prior for YOLO's search + updating the basketball location + Kalman modifies YOLO's detected basketball location very little\\

Jeff's Work:\
`EE_332_Final_Project.ipynb`: Google Colab notebook of our algorithm (prior + YOLO --> EdgeSAM --> RANSAC --> Cone Fitting --> Scale Cone Center Ray by R_ball/sin(theta) for 3D position of basketball to camera in camera's frame\
`EE_332_Final_Project_Eval.ipynb`: Google Colab notebook of testing our algorithm against the DeepSport dataset\\

Resulting Files:\
`DeepSportErrorDistribution.png` & `NormalizedDeepSportErrorDistribution.png`: Graphs of error distribution of our algorithm in EE_332_Final_Project.ipynb over all images in the DeepSport dataset\
`best.pt`: the fine-tuned YOLO model we used (trained by Mathias)
