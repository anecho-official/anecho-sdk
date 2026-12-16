'use strict';
module.exports = {
  ...require('./processor'),
  ...require('./container'),
  ...require('./wav'),
  ...require('./license'),
  ...require('./telemetry'),
  segmentationDetector: require('./adaptive').segmentationDetector,
  Executor: require('./executor').Executor,
  State: require('./executor').State,
};
