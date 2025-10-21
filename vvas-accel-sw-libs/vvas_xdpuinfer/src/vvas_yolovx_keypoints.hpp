#pragma once
#include "vvas_xdpupriv.hpp"
#include <yolovx_keypoints/yolovx_keypoints.hpp>

class vvas_yolovx_keypoints : public vvas_xdpumodel
{

  int log_level = 0;
  std::unique_ptr < vitis::ai::YOLOvXKeyPoints > model;

public:

  vvas_yolovx_keypoints (vvas_xkpriv * kpriv, const std::string & model_name,
      bool need_preprocess);

  virtual int run (vvas_xkpriv * kpriv, std::vector<cv::Mat>& images,
      GstInferencePrediction **predictions);

  virtual int requiredwidth (void);
  virtual int requiredheight (void);
  virtual int supportedbatchsz (void);
  virtual int close (void);

  virtual ~vvas_yolovx_keypoints ();
};
